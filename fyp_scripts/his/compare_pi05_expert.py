#!/usr/bin/env python3
"""Compare full and shallow PI05 actions with the expert, per trajectory."""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/home/fyp/work/iros2027/work/model/huggingface")

import pandas as pd
import torch
from peft import PeftModel

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

WORK = Path("/home/fyp/work/iros2027/work")
DATASET = WORK / "data/libero_lerobot"
MODEL = WORK / "model/pi05_libero_finetuned_v044"
CHECKPOINTS = WORK / "lerobot/outputs/train/pi05_shallow_lora_20261219_170701/checkpoints"
OUTPUT = WORK / "lerobot/outputs/eval/pi05_expert_comparison_r128_5episodes.jsonl"
DEVICE = "cuda:0"


def main():
    meta = LeRobotDatasetMetadata("lerobot/libero", root=DATASET)
    episodes = set()
    for path in (DATASET / "data").rglob("*.parquet"):
        rows = pd.read_parquet(path, columns=["task_index", "episode_index"])
        episodes.update(rows.loc[rows.task_index == 20, "episode_index"].tolist())
    episodes = sorted(episodes)[:5]
    dataset = LeRobotDataset(
        "lerobot/libero", root=DATASET, episodes=episodes, video_backend="pyav",
        delta_timestamps={"action": [i / meta.fps for i in range(10)]},
    )
    config = PreTrainedConfig.from_pretrained(MODEL, local_files_only=True)
    config.device = DEVICE
    config.compile_model = False
    config.shallow_lora = True
    config.gradient_checkpointing = False
    config.num_inference_steps = 10
    policy = PI05Policy.from_pretrained(MODEL, config=config, local_files_only=True).to(DEVICE).eval()
    steps = (2000, 4000, 6000, 8000, 10000, 12000)
    adapter = PeftModel.from_pretrained(policy, CHECKPOINTS / "002000/pretrained_model", adapter_name="step2000")
    for step in steps[1:]:
        adapter.load_adapter(CHECKPOINTS / f"{step:06d}/pretrained_model", adapter_name=f"step{step}")
    adapter.eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=MODEL,
        preprocessor_overrides={"device_processor": {"device": DEVICE}},
    )
    generator = torch.Generator(device=DEVICE).manual_seed(20261220)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w") as output, torch.inference_mode():
        for index in range(len(dataset)):
            sample = dataset[index]
            frame = int(sample["frame_index"])
            if frame % 10:
                continue
            batch = preprocessor(sample)
            expert = batch["action"][:10, :7].unsqueeze(0)
            valid = ~sample["action_is_pad"][:10].to(DEVICE)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), device=DEVICE, generator=generator)
            with adapter.disable_adapter():
                full = policy.predict_action_chunk(batch, noise=noise.clone())[:, :10, :7]
            for step in steps:
                adapter.set_adapter(f"step{step}")
                shallow = policy.predict_action_chunk(batch, noise=noise.clone())[:, :10, :7]
                record = {"episode": int(sample["episode_index"]), "frame": frame,
                          "valid_steps": int(valid.sum()), "checkpoint": step}
                for name, left, right in (("full_expert", full, expert), ("shallow_expert", shallow, expert),
                                          ("shallow_full", shallow, full)):
                    squared = (left[:, valid] - right[:, valid]).float().square()
                    record[name] = squared.mean().item()
                    record[name + "_gripper"] = squared[..., -1].mean().item()
                output.write(json.dumps(record, allow_nan=False) + "\n")
            if frame == 0:
                print(f"Episode {record['episode']} ({index + 1}/{len(dataset)})", flush=True)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
