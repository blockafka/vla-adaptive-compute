#!/usr/bin/env python3
"""Score expert observations by shallow PI05 action error."""

import argparse
import json
import os
from pathlib import Path
import time

WORK = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(WORK / "model/huggingface"))

import pandas as pd
import torch
from peft import PeftModel

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

DATASET = WORK / "data/libero_lerobot"
MODEL = WORK / "model/pi05_libero_finetuned_v044"
ADAPTER = WORK / "lerobot/outputs/train/pi05_shallow_lora_20261220_104816/checkpoints/010000/pretrained_model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--episodes", type=int, nargs="+", help="Expert episode IDs (default: first episode)")
    selection.add_argument("--all", action="store_true", help="Score every episode of task_index 20")
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--output", type=Path, default=WORK / "lerobot/outputs/eval/pi05_expert_frame_scores.jsonl")
    args = parser.parse_args()

    episodes = set()
    for path in (DATASET / "data").rglob("*.parquet"):
        rows = pd.read_parquet(path, columns=["task_index", "episode_index"])
        episodes.update(rows.loc[rows.task_index == 20, "episode_index"].tolist())
    if not episodes:
        raise ValueError("No episodes found for task_index 20")
    selected = sorted(episodes) if args.all else (args.episodes or [min(episodes)])
    if len(set(selected)) != len(selected) or not set(selected).issubset(episodes):
        parser.error("episode IDs must be unique and belong to task_index 20")
    if not (args.adapter / "adapter_config.json").is_file() or not (args.adapter / "adapter_model.safetensors").is_file():
        parser.error(f"adapter files not found in {args.adapter}")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}; choose another --output")

    meta = LeRobotDatasetMetadata("lerobot/libero", root=DATASET)
    dataset = LeRobotDataset(
        "lerobot/libero", root=DATASET, episodes=selected, video_backend="pyav",
        delta_timestamps={"action": [i / meta.fps for i in range(10)]},
    )
    config = PreTrainedConfig.from_pretrained(MODEL, local_files_only=True)
    config.device = args.device
    config.compile_model = False
    config.shallow_lora = True
    config.shallow_lora_num_inference_steps = 1
    config.gradient_checkpointing = False
    policy = PI05Policy.from_pretrained(MODEL, config=config, local_files_only=True).to(args.device).eval()
    adapter = PeftModel.from_pretrained(policy, args.adapter).eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=MODEL,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    last_episode = None
    with args.output.open("x") as output, torch.inference_mode():
        for index in range(len(dataset)):
            sample = dataset[index]
            episode, frame = int(sample["episode_index"]), int(sample["frame_index"])
            if episode != last_episode:
                print(f"Episode {episode}: {index}/{len(dataset)} frames", flush=True)
                last_episode = episode
            batch = preprocessor(sample)
            expert = batch["action"][:10, :7].unsqueeze(0)
            valid = ~sample["action_is_pad"][:10].to(args.device)
            if not valid.any():
                raise ValueError(f"No valid actions: episode {episode}, frame {frame}")
            # Each observation has a stable noise sample, even when episodes are scored separately.
            generator = torch.Generator(device=args.device).manual_seed(args.seed + episode * 1_000_000 + frame)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), device=args.device, generator=generator)
            shallow = policy.predict_action_chunk(batch, noise=noise)[:, :10, :7]
            squared = (shallow[:, valid] - expert[:, valid]).float().square()
            record = {
                "episode": episode, "frame": frame, "valid_steps": int(valid.sum()),
                "mse": squared.mean().item(), "gripper_mse": squared[..., -1].mean().item(),
                "adapter": str(args.adapter.resolve()), "seed": args.seed,
            }
            output.write(json.dumps(record, allow_nan=False) + "\n")
    print(f"Saved {len(dataset)} scores to {args.output} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
