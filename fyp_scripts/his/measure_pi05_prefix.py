#!/usr/bin/env python3
"""Compare prefix timings on real LIBERO observations and cache snapshots."""

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["libero_spatial", "libero_10"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--full-episode", action="store_true", help="measure every cached action chunk once")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    work = repo.parent
    env = work / "env" / "lerobot-pi05"
    python = env / "bin" / "python"
    if Path(sys.executable).resolve() != python.resolve():
        os.execv(str(python), [str(python), __file__, *sys.argv[1:]])
    os.environ["LIBERO_CONFIG_PATH"] = str(env / "etc" / "libero")
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["HF_HUB_CACHE"] = str(work / "model" / "huggingface" / "hub")

    import torch
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch
    from lerobot.scripts.lerobot_eval import main as eval_main

    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("device must be a visible CUDA device, e.g. cuda:0")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    physical = visible[device.index].strip() if visible != [""] else str(device.index)
    if physical.isdigit():
        os.environ["MUJOCO_EGL_DEVICE_ID"] = physical

    output = repo / "outputs" / "analysis" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{args.suite}_prefix"
    output.mkdir(parents=True)
    timing_path = output / "chunk_timings.csv"
    timing_path.write_text("task,episode,chunk_id,latency_ms\n")
    os.environ["FYP_CHUNK_TIMING_PATH"] = str(timing_path)

    # Full episodes measure each cached chunk once; the default repeats one snapshot.
    warmup, repeats = (0, 1) if args.full_episode else (3, 20)
    snapshots_per_episode = float("inf") if args.full_episode else 1
    ratios = (0.25, 0.5, 0.75, 1.0)
    records = []
    episode_snapshots = 0
    active = None
    original_images = PI05Pytorch._embed_images
    original_partial = PI05Pytorch.partial_prefix_forward
    original_oracle = PI05Policy.oracle_joint_actions

    def timed(call):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = call()
        torch.cuda.synchronize(device)
        return result, (time.perf_counter() - start) * 1000

    def encode_images(model, images, masks):
        result, elapsed = timed(lambda: original_images(model, images, masks))
        active["vision_ms"] = elapsed
        return result

    def partial_forward(model, embeddings, attention_mask, position_ids, image_length, selected, pad_mask=None):
        active["refreshed"] = selected.numel()
        result, elapsed = timed(lambda: original_partial(
            model, embeddings, attention_mask, position_ids, image_length, selected, pad_mask
        ))
        active["transformer_ms"] = elapsed
        return result

    def measure_oracle(policy, images, img_masks, tokens, masks, noise, action_dim, model_inputs):
        nonlocal active, episode_snapshots
        model = policy.model
        previous_cache = model.visual_cache
        if previous_cache is None:
            episode_snapshots = 0
        elif episode_snapshots < snapshots_per_episode:
            episode_snapshots += 1
            # Record the matching oracle-call index; task and chunk IDs are added after eval.
            samples = []
            fixed_noise = noise
            if fixed_noise is None:
                shape = (tokens.shape[0], policy.config.chunk_size, policy.config.max_action_dim)
                fixed_noise = model.sample_noise(shape, device)
            PI05Pytorch._embed_images = encode_images
            PI05Pytorch.partial_prefix_forward = partial_forward
            try:
                for ratio in ratios:
                    for iteration in range(warmup + repeats):
                        model.visual_cache = deepcopy(previous_cache)
                        active = {"target_ratio": ratio}
                        prefix, prefix_ms = timed(lambda: model.sample_actions(
                            images, img_masks, tokens, masks, noise=fixed_noise,
                            visual_refresh_ratio=ratio, return_prefix=True, **model_inputs
                        ))
                        _, action_ms = timed(lambda: model.actions_from_prefix(*prefix, fixed_noise, 2))
                        if iteration >= warmup:
                            active.update({"repeat": iteration - warmup + 1,
                                           "prefix_ms": prefix_ms, "action_ms": action_ms})
                            samples.append(active)
            finally:
                model.visual_cache = previous_cache
                PI05Pytorch._embed_images = original_images
                PI05Pytorch.partial_prefix_forward = original_partial
                active = None
            records.append(samples)
            # Reuse the generated noise in the real oracle to avoid changing its inference input.
            noise = fixed_noise
            return original_oracle(policy, images, img_masks, tokens, masks, noise, action_dim, model_inputs)
        records.append([])
        return original_oracle(policy, images, img_masks, tokens, masks, noise, action_dim, model_inputs)

    PI05Policy.oracle_joint_actions = measure_oracle
    sys.argv = [sys.argv[0],
        f"--policy.path={work / 'model' / 'pi05_libero_finetuned_v044'}",
        f"--policy.device={device}", "--policy.compile_model=false", "--policy.n_action_steps=10",
        "--policy.visual_cache_ranked_refresh=true", "--policy.visual_cache_oracle_threshold=0.02",
        "--policy.action_oracle_threshold=0.02", "--env.type=libero", f"--env.task={args.suite}",
        f"--env.task_ids={json.dumps(args.task_ids)}", "--eval.n_episodes=1", "--eval.batch_size=1",
        "--eval.max_episodes_rendered=0", f"--output_dir={output}"]
    print(f"Timing output: {output}", flush=True)
    try:
        eval_main()
    finally:
        PI05Policy.oracle_joint_actions = original_oracle

    with (output / "visual_oracle.jsonl").open() as source:
        oracle_records = [json.loads(line) for line in source]
    if len(oracle_records) != len(records):
        raise RuntimeError("Oracle calls do not match recorded task and chunk IDs")
    fields = ("task", "episode", "chunk_id", "target_ratio", "selected", "refreshed", "repeat",
              "vision_ms", "transformer_ms", "prefix_ms", "action_ms")
    rows = []
    for oracle, samples in zip(oracle_records, records, strict=True):
        for sample in samples:
            rows.append({**{key: oracle[key] for key in fields[:3]}, **sample,
                         "selected": sample["target_ratio"] == oracle["ratio"]})
    with (output / "prefix_components.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["target_ratio"], row["refreshed"])].append(row)
    for (ratio, refreshed), group in sorted(groups.items()):
        print(f"ratio={ratio:.2f}, refreshed={refreshed}, samples={len(group)}")
        for key in ("vision_ms", "transformer_ms", "prefix_ms", "action_ms"):
            values = [row[key] for row in group]
            print(f"  {key}: median={statistics.median(values):.2f}, mean={statistics.mean(values):.2f}, "
                  f"range={min(values):.2f}–{max(values):.2f} ms")
    print(f"Measurements: {output / 'prefix_components.csv'}")


if __name__ == "__main__":
    main()
