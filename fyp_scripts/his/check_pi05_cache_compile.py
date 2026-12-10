#!/usr/bin/env python3
"""Check compiled PI05 visual-cache inference while changing refresh ratios."""

import argparse
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch._dynamo.utils import counters

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


def compare(name, expected, actual):
    error = (expected.float() - actual.float()).abs().max().item()
    close = torch.isclose(actual.float(), expected.float(), atol=0.02, rtol=0.02)
    different = (~close).sum().item()
    print(f"  {name}: maximum absolute error = {error:.6g}, outside tolerance = {different}/{close.numel()}")
    return different == 0


def compare_cache(eager, compiled):
    passed = True
    if eager["ranking"] is not None:
        for name in ("selected", "forced"):
            eager_positions = eager["ranking"][name].sort().values
            compiled_positions = compiled["ranking"][name].sort().values
            if not torch.equal(eager_positions, compiled_positions):
                print(f"  Different {name} positions")
                passed = False
    elif compiled["ranking"] is not None:
        print("  Different initial ranking state")
        passed = False
    if not torch.equal(eager["age"], compiled["age"]):
        print("  Different cache ages")
        passed = False

    for kind, index in (("K", 0), ("V", 1)):
        errors = []
        different = 0
        for eager_layer, compiled_layer in zip(eager["kv"], compiled["kv"], strict=True):
            expected, actual = eager_layer[index].float(), compiled_layer[index].float()
            errors.append((expected - actual).abs().max().item())
            different += (~torch.isclose(actual, expected, atol=0.02, rtol=0.02)).sum().item()
        print(f"  {kind}: maximum absolute error across {len(errors)} layers = {max(errors):.6g}, "
              f"outside tolerance = {different}")
        passed = (different == 0) and passed
    for name in ("anchor", "image_attention", "text_attention"):
        passed = compare(name, eager[name], compiled[name]) and passed
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compile-mode", default="max-autotune", choices=("default", "reduce-overhead", "max-autotune"))
    args = parser.parse_args()

    device = torch.device(args.device)
    model_path = Path(__file__).resolve().parents[2] / "model" / "pi05_libero_finetuned_v044"
    config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
    config.device = str(device)
    config.compile_model = False
    config.n_action_steps = 10
    config.visual_cache_ranked_refresh = True
    config.visual_cache_oracle_threshold = None
    print(f"Loading model on {device}...")
    policy = PI05Policy.from_pretrained(model_path, config=config, local_files_only=True).to(device).eval()
    model = policy.model

    torch.manual_seed(0)
    batch = {
        name: torch.rand(1, *feature.shape, device=device)
        for name, feature in config.image_features.items()
        if "empty_camera" not in name
    }
    batch[OBS_LANGUAGE_TOKENS] = torch.ones((1, config.tokenizer_max_length), dtype=torch.long, device=device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.zeros_like(batch[OBS_LANGUAGE_TOKENS], dtype=torch.bool)
    batch[OBS_LANGUAGE_ATTENTION_MASK][:, :32] = True
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=device)
    images, image_masks = policy._preprocess_images(batch)
    tokens = batch[OBS_LANGUAGE_TOKENS]
    text_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]

    sample_actions = model.sample_actions
    compiled_sample_actions = torch.compile(sample_actions, mode=args.compile_mode)
    ratios = (0.25, 0.5, 0.75, 1.0) * 2
    action_dim = config.output_features[ACTION].shape[0]
    passed = True
    print("Use TORCH_LOGS=recompiles,graph_breaks to inspect recompilation and eager fallback.")

    with torch.inference_mode():
        # Use inference tensors for every chunk so their dispatch state stays consistent.
        images = [image.clone() for image in images]
        # Compare first-chunk full refresh before testing the partial-refresh sequence.
        print("\nFirst chunk: full refresh")
        eager_actions = sample_actions(images, image_masks, tokens, text_mask, noise=noise)
        eager_cache = model.visual_cache
        model.visual_cache = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        graphs_before = counters["stats"]["unique_graphs"]
        start = time.perf_counter()
        compiled_actions = compiled_sample_actions(images, image_masks, tokens, text_mask, noise=noise)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000
        graphs_added = counters["stats"]["unique_graphs"] - graphs_before
        print(f"  elapsed={elapsed_ms:.1f} ms, new graphs={graphs_added}")
        passed = compare("All actions", eager_actions, compiled_actions) and passed
        passed = compare("Executed actions", eager_actions[:, :10, :action_dim],
                         compiled_actions[:, :10, :action_dim]) and passed
        passed = compare_cache(eager_cache, model.visual_cache) and passed
        cache = deepcopy(eager_cache)
        images = [image.clone() for image in images]
        images[0] = (images[0] + 0.05).clamp(-1, 1)

        for step in range(len(ratios) + 1):
            forced_case = step == len(ratios)
            ratio = 0.25 if forced_case else ratios[step]
            if forced_case:
                # Force one more token than the 25% budget to reach the over-budget path.
                cache = deepcopy(cache)
                cache["age"].zero_()
                valid = torch.nonzero(cache["valid"][0], as_tuple=True)[0]
                budget = (valid.numel() + 3) // 4
                cache["age"][0, valid[:budget + 1]] = config.visual_cache_max_age

            print(f"\nStep {step + 1}: target={ratio:.0%}" + (" (forced age case)" if forced_case else ""))
            model.visual_cache = deepcopy(cache)
            eager_actions = sample_actions(images, image_masks, tokens, text_mask, noise=noise, visual_refresh_ratio=ratio)
            eager_cache = model.visual_cache

            model.visual_cache = deepcopy(cache)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            graphs_before = counters["stats"]["unique_graphs"]
            start = time.perf_counter()
            compiled_actions = compiled_sample_actions(
                images, image_masks, tokens, text_mask, noise=noise, visual_refresh_ratio=ratio
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - start) * 1000
            graphs_added = counters["stats"]["unique_graphs"] - graphs_before
            compiled_cache = model.visual_cache
            ranking = compiled_cache["ranking"]
            print(f"  refreshed={ranking['selected'].numel()}, forced={ranking['forced'].numel()}, "
                  f"elapsed={elapsed_ms:.1f} ms, new graphs={graphs_added}")
            if forced_case and ranking["selected"].numel() <= budget:
                raise AssertionError("Forced-age case did not exceed the target budget")
            if forced_case and ranking["selected"].numel() != math.ceil(valid.numel() * 0.5):
                raise AssertionError("Forced-age case did not expand to the 50% budget")
            passed = compare("All actions", eager_actions, compiled_actions) and passed
            passed = compare("Executed actions", eager_actions[:, :10, :action_dim],
                             compiled_actions[:, :10, :action_dim]) and passed
            passed = compare_cache(eager_cache, compiled_cache) and passed

            # Continue the sequence from the eager result so both paths use the same next snapshot.
            cache = eager_cache

    print(f"\nChecks {'passed' if passed else 'found differences'} (atol=0.02, rtol=0.02); inputs were synthetic.")
    print("Elapsed time includes any compilation; new graphs do not count every kind of recompile.")
    print("Inspect the logs: successful execution does not mean every operation was compiled.")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
