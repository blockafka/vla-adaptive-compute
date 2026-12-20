#!/usr/bin/env python
"""Collect 10-step PI05 teacher actions for LIBERO expert observations."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/fyp/work/iros2027/work/model/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


WORK = Path("/home/fyp/work/iros2027/work")
DATASET = WORK / "data/libero_lerobot"
MODEL = WORK / "model/pi05_libero_finetuned_v044"
CAMERAS = ("observation.images.image", "observation.images.image2")


def find_episodes(meta, task_id, count):
    """Find episode IDs from frame metadata, without decoding videos."""
    if task_id is None:
        episodes = list(range(meta.total_episodes))
    else:
        found = set()
        for path in sorted((DATASET / "data").rglob("*.parquet")):
            rows = pd.read_parquet(path, columns=["task_index", "episode_index"])
            found.update(rows.loc[rows["task_index"] == task_id, "episode_index"].tolist())
        episodes = sorted(found)
    if not episodes:
        raise ValueError(f"No episodes found for task {task_id}.")
    if count is not None and len(episodes) < count:
        raise ValueError(f"Only {len(episodes)} episodes found; requested {count}.")
    return episodes[:count] if count is not None else episodes


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collection_metadata(meta):
    weights = MODEL / "model.safetensors"
    stat = weights.stat()
    files = [
        DATASET / "meta/info.json", DATASET / "meta/stats.json", DATASET / "meta/tasks.parquet",
        MODEL / "config.json", MODEL / "policy_preprocessor.json",
        MODEL / "policy_preprocessor_step_2_normalizer_processor.safetensors",
        Path(__file__).resolve().parents[1] / "src/lerobot/policies/pi05/modeling_pi05.py",
        Path(__file__).resolve().parents[1] / "src/lerobot/policies/pi05/processor_pi05.py",
    ]
    files.extend(sorted((DATASET / "meta/episodes").rglob("*.parquet")))
    return {
        "dataset": str(DATASET),
        "dataset_repo": "lerobot/libero",
        "dataset_codebase_version": meta.info.codebase_version,
        "model": str(MODEL),
        "model_weights_size": stat.st_size,
        "model_weights_mtime_ns": stat.st_mtime_ns,
        "file_sha256": {str(path): file_hash(path) for path in files},
        "torch_version": str(torch.__version__),
        "compile_model": False,
        "visual_cache": False,
        "num_inference_steps": 10,
        "noise": "float32, [frames, 50, 32], initial action noise",
        "action": "float32, [frames, 50, 7], normalized model output before postprocessing",
    }


def load_teacher(device):
    config = PreTrainedConfig.from_pretrained(MODEL, local_files_only=True)
    config.device = device
    config.compile_model = False
    config.num_inference_steps = 10
    config.visual_cache_random_half_refresh = False
    config.visual_cache_ranked_refresh = False
    config.visual_cache_oracle_threshold = None
    config.action_oracle_threshold = None
    if config.use_visual_memory or config.use_proprioceptive_memory:
        raise ValueError("This collector expects the PI05 model without observation memory.")
    policy = PI05Policy.from_pretrained(MODEL, config=config, local_files_only=True).to(device).eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=MODEL,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, preprocessor


@torch.inference_mode()
def predict_teacher(sample, policy, preprocessor, device, noise=None):
    observation = {key: sample[key] for key in (*CAMERAS, "observation.state", "task")}
    batch = preprocessor(observation)
    if noise is None:
        noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, device=device)
    else:
        noise = noise.unsqueeze(0).to(device)
    action = policy.predict_action_chunk(batch, noise=noise)
    if not torch.isfinite(action).all():
        raise ValueError("Teacher produced non-finite actions.")
    return noise[0].cpu(), action[0].float().cpu()


def save_episode(output, episode_id, task_id, device, samples, episode_info):
    expected_length = episode_info["length"]
    first_index = episode_info["dataset_from_index"]
    if [sample[0] for sample in samples] != list(range(expected_length)):
        raise ValueError(f"Episode {episode_id} is incomplete or its frames are out of order.")
    if [sample[1] for sample in samples] != list(range(first_index, first_index + expected_length)):
        raise ValueError(f"Episode {episode_id} has unexpected dataset indices.")
    data = {
        "episode_index": episode_id,
        "task_index": task_id,
        "device": device,
        "frame_index": torch.tensor([sample[0] for sample in samples], dtype=torch.int64),
        "dataset_index": torch.tensor([sample[1] for sample in samples], dtype=torch.int64),
        "noise": torch.stack([sample[2] for sample in samples]),
        "action": torch.stack([sample[3] for sample in samples]),
    }
    path = output / f"episode_{episode_id:06d}.pt"
    temporary_path = path.with_suffix(".pt.tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)
    print(f"Saved {path.name}: {len(samples)} frames, {path.stat().st_size / 1024**2:.2f} MiB", flush=True)


def completed_episodes(output, episode_ids, meta, task_id=None):
    completed = []
    for episode_id in episode_ids:
        path = output / f"episode_{episode_id:06d}.pt"
        if not path.exists():
            continue
        info = meta.episodes[episode_id]
        length = info["length"]
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            valid = (
                data["episode_index"] == episode_id
                and isinstance(data["task_index"], int)
                and 0 <= data["task_index"] < meta.total_tasks
                and (task_id is None or data["task_index"] == task_id)
                and data["noise"].shape == (length, 50, 32)
                and data["action"].shape == (length, 50, 7)
                and torch.equal(data["frame_index"], torch.arange(length))
                and torch.equal(data["dataset_index"], torch.arange(info["dataset_from_index"], info["dataset_to_index"]))
                and bool(torch.isfinite(data["noise"]).all())
                and bool(torch.isfinite(data["action"]).all())
            )
        except Exception as exc:
            raise ValueError(f"Cannot read completed episode {path}: {exc}") from exc
        if not valid:
            raise ValueError(f"Completed episode is invalid: {path}")
        completed.append(episode_id)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, help="Collect only this dataset task index (default: all)")
    parser.add_argument("--episodes", type=int, help="Limit the number of episodes (default: all)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=WORK / "data/pi05_teacher")
    parser.add_argument("--shard-index", type=int, default=0, help="Episode partition index (starts at 0)")
    parser.add_argument("--num-shards", type=int, default=1, help="Number of episode partitions")
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be between 0 and --num-shards minus 1")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another collector is using {args.output}") from exc
        collect(args)


def collect(args):
    meta = LeRobotDatasetMetadata("lerobot/libero", root=DATASET)
    episode_ids = find_episodes(meta, args.task_id, args.episodes)
    episode_ids = [episode for episode in episode_ids if episode % args.num_shards == args.shard_index]
    metadata = collection_metadata(meta)
    if args.num_shards > 1:
        metadata["shard_index"] = args.shard_index
        metadata["num_shards"] = args.num_shards
    metadata_path = args.output / "metadata.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError("Dataset or teacher configuration changed; use a new output directory.")
    else:
        if any(path.name not in {".lock", "metadata.json.tmp"} for path in args.output.iterdir()):
            raise ValueError("Output contains files but has no metadata.json; use a new directory.")
        temporary_path = args.output / "metadata.json.tmp"
        temporary_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        os.replace(temporary_path, metadata_path)

    done = completed_episodes(args.output, episode_ids, meta, args.task_id)
    remaining = sorted(set(episode_ids) - set(done))
    print(f"Selected {len(episode_ids)} episodes; {len(done)} complete, {len(remaining)} remaining.", flush=True)
    if not remaining:
        print("All selected episodes are already complete.", flush=True)
        return

    dataset = LeRobotDataset("lerobot/libero", root=DATASET, episodes=remaining, video_backend="pyav")
    print(f"Collecting {len(dataset)} frames on {args.device}.", flush=True)
    policy, preprocessor = load_teacher(args.device)

    start = time.perf_counter()
    current_episode = None
    current_task = None
    samples = []
    saved_ids = set()
    repeat_max_error = None
    for index in range(len(dataset)):
        sample = dataset[index]
        episode_id = int(sample["episode_index"])
        task_id = int(sample["task_index"])
        if current_episode is not None and episode_id != current_episode:
            save_episode(args.output, current_episode, current_task, args.device, samples, meta.episodes[current_episode])
            saved_ids.add(current_episode)
            samples = []
            current_task = None
        if episode_id in saved_ids:
            raise ValueError(f"Episode {episode_id} appeared more than once.")
        current_episode = episode_id
        if (args.task_id is not None and task_id != args.task_id) or (current_task is not None and task_id != current_task):
            raise ValueError(f"Episode {episode_id} contains a different task.")
        current_task = task_id
        noise, action = predict_teacher(sample, policy, preprocessor, args.device)
        if repeat_max_error is None:
            _, repeated_action = predict_teacher(sample, policy, preprocessor, args.device, noise=noise)
            repeat_max_error = (action - repeated_action).abs().max().item()
            print(f"First-frame action repeat max error: {repeat_max_error:.8g}", flush=True)
        samples.append((int(sample["frame_index"]), int(sample["index"]), noise, action))
        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(dataset)} frames", flush=True)
    if samples:
        save_episode(args.output, current_episode, current_task, args.device, samples, meta.episodes[current_episode])
        saved_ids.add(current_episode)
    if saved_ids != set(remaining):
        raise ValueError("Dataset did not yield every selected episode.")

    elapsed = time.perf_counter() - start
    size = sum(path.stat().st_size for path in args.output.glob("episode_*.pt"))
    summary = {
        "selected_episodes": len(episode_ids),
        "previously_completed_episodes": len(done),
        "newly_completed_episodes": len(remaining),
        "new_frames": len(dataset),
        "new_collection_seconds": elapsed,
        "new_seconds_per_frame": elapsed / len(dataset),
        "first_frame_repeat_max_error": repeat_max_error,
        "all_episode_files_bytes": size,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
