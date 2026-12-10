#!/usr/bin/env python3
"""Step through visual cache initialization, ranking and oracle selection."""

import argparse
from pathlib import Path

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()

    device = torch.device(args.device)
    model_path = Path(__file__).resolve().parents[2] / "model" / "pi05_libero_finetuned_v044"
    config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
    config.device = str(device)
    config.compile_model = False
    config.n_action_steps = 10
    config.visual_cache_ranked_refresh = True
    config.visual_cache_oracle_threshold = args.threshold
    policy = PI05Policy.from_pretrained(model_path, config=config, local_files_only=True).to(device).eval()

    # Synthetic images and token IDs expose the model path; they are not a LIBERO rollout.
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

    with torch.inference_mode():
        # First chunk: full prefix computation initializes the cache.
        first_actions = policy.predict_action_chunk(batch, noise=noise)
        first_cache = policy.model.visual_cache
        print(f"First chunk: actions={tuple(first_actions.shape)}, valid tokens={int(first_cache['valid'].sum())}")

        # Second observation: the oracle evaluates four ratios from the same cache.
        camera_name = next(name for name in config.image_features if name in batch)
        batch[camera_name] = (batch[camera_name] + 0.05).clamp(0, 1)
        second_actions = policy.predict_action_chunk(batch, noise=noise)
        cache = policy.model.visual_cache
        ranking = cache["ranking"]
        oracle = policy.model.visual_oracle
        print(f"Second chunk: actions={tuple(second_actions.shape)}, selected={ranking['selected'].numel()}")
        print(f"Ratios: (0.25, 0.5, 0.75, 1.0), action MSE: {oracle['errors']}")
        print(f"Threshold: {args.threshold}, chosen ratio: {oracle['ratio']}")
        print("Inspect cache, ranking and oracle here; step into predict_action_chunk for the model code.")

        policy.reset()
        assert policy.model.visual_cache is None
        print("Reset cleared the visual cache.")


if __name__ == "__main__":
    main()
