#!/usr/bin/env python3
"""Evaluate Pi05 on LIBERO, splitting tasks across GPUs."""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    """Launch one LIBERO evaluation worker per selected GPU."""
    parser = argparse.ArgumentParser(description="Evaluate Pi05 on LIBERO tasks.")
    parser.add_argument("--task-ids", type=int, nargs="+", help="Task IDs (default: all in the suite)")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per task (default: 5)")
    parser.add_argument("--n-action-steps", type=int, default=10, help="Actions executed per chunk (default: 10)")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--visual-cache-random-half-refresh", action="store_true", help="Refresh a random 50%% of visual tokens")
    cache.add_argument("--visual-cache-ranked-refresh", action="store_true", help="Ranked refresh with a 50%% target and an age limit")
    cache.add_argument("--visual-cache-oracle-threshold", type=float, nargs="?", const=0.08,
                       help="Enable ideal refresh with this action MSE threshold (default when enabled: 0.08)")
    parser.add_argument("--action-oracle-threshold", type=float,
                        help="Enable joint oracle with this action MSE threshold; requires visual oracle")
    parser.add_argument("--visual-cache-max-age", type=int, default=4, help="Force ranked tokens to refresh after this many misses (default: 4)")
    parser.add_argument("--no-compile", action="store_true", help="Disable compilation for baseline comparisons")
    parser.add_argument("--compare-lora-6", type=Path, help="Compare a six-layer LoRA adapter with the full policy")
    parser.add_argument("--compare-lora-3", type=Path, help="Add a three-layer adapter to the six-layer oracle")
    parser.add_argument("--lora-oracle-threshold", type=float, help="Choose the shallow path when action MSE is at most this value")
    parser.add_argument("--shallow-inference-steps", type=int,
                        help="Shallow denoising steps (default: 1 for oracle, otherwise 10)")
    videos = parser.add_mutually_exclusive_group()
    videos.add_argument(
        "--max-episodes-rendered", type=int,
        help="Maximum videos per task; explicitly set to 0 to disable all videos",
    )
    videos.add_argument(
        "--save-failed-videos", action="store_true",
        help="Save a video for every failed episode (default with --compare-lora-3)",
    )
    parser.add_argument(
        "--suite", default="libero_spatial",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
        help="LIBERO suite (default: libero_spatial)",
    )
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--devices", nargs="+", help="Devices, e.g. cuda:2 cuda:3 (default: all visible GPUs)")
    devices.add_argument("--device", help="Single device, e.g. cuda:2")
    args = parser.parse_args()

    oracle_experiment = args.lora_oracle_threshold is not None
    if args.shallow_inference_steps is None:
        args.shallow_inference_steps = 1 if oracle_experiment else 10

    if args.episodes < 1:
        parser.error("episodes must be positive")
    if args.shallow_inference_steps < 1:
        parser.error("shallow-inference-steps must be positive")
    if oracle_experiment and args.shallow_inference_steps != 1:
        parser.error("the LoRA oracle experiment requires --shallow-inference-steps=1")
    if not 1 <= args.n_action_steps <= 50:
        parser.error("n-action-steps must be between 1 and 50")
    if args.max_episodes_rendered is None:
        args.max_episodes_rendered = 0
        args.save_failed_videos = args.save_failed_videos or args.compare_lora_3 is not None
    elif args.max_episodes_rendered < 0:
        parser.error("max-episodes-rendered must be non-negative")
    if args.visual_cache_max_age < 1:
        parser.error("visual-cache-max-age must be positive")
    for name, threshold in (
        ("visual-cache-oracle-threshold", args.visual_cache_oracle_threshold),
        ("action-oracle-threshold", args.action_oracle_threshold),
        ("lora-oracle-threshold", args.lora_oracle_threshold),
    ):
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
            parser.error(f"{name} must be finite and non-negative")
    if args.action_oracle_threshold is not None and args.visual_cache_oracle_threshold is None:
        parser.error("action-oracle-threshold requires a visual oracle")
    if args.action_oracle_threshold is not None and args.n_action_steps != 10:
        parser.error("the joint oracle requires --n-action-steps=10")
    use_oracle = args.visual_cache_oracle_threshold is not None
    use_ranked_cache = args.visual_cache_ranked_refresh or use_oracle
    use_visual_cache = args.visual_cache_random_half_refresh or use_ranked_cache
    if (oracle_experiment or args.compare_lora_3) and not (
        oracle_experiment and args.compare_lora_3 and args.compare_lora_6
    ):
        parser.error("LoRA oracle requires --compare-lora-6, --compare-lora-3 and --lora-oracle-threshold")
    if args.compare_lora_6 and (use_visual_cache or args.n_action_steps != 10):
        parser.error("--compare-lora-6 requires visual cache disabled and --n-action-steps=10")

    repo_dir = Path(__file__).resolve().parents[1]
    work_dir = repo_dir.parent
    base_model = (work_dir / "model" / "pi05_libero_finetuned_v044").resolve()
    adapters = {
        "FYP_LORA_ADAPTER": args.compare_lora_6,
        "FYP_LORA_3_ADAPTER": args.compare_lora_3,
    }
    env_dir = work_dir / "env" / "lerobot-pi05"
    env = os.environ.copy()
    for name, path in adapters.items():
        env.pop(name, None)
        if path is None:
            continue
        metadata = path / "adapter_config.json"
        if not metadata.is_file():
            parser.error(f"Expected adapter_config.json in {path}")
        adapter_config = json.loads(metadata.read_text())
        if Path(adapter_config["base_model_name_or_path"]).resolve() != base_model:
            parser.error(f"LoRA adapter {path} was trained on a different base model")
        env[name] = str(path.resolve())
    env.pop("LORA_ORACLE_THRESHOLD", None)
    env["LIBERO_CONFIG_PATH"] = str(env_dir / "etc" / "libero")
    env["MUJOCO_GL"] = "egl"
    env["HF_HUB_CACHE"] = str(work_dir / "model" / "huggingface" / "hub")
    if args.lora_oracle_threshold is not None:
        env["LORA_ORACLE_THRESHOLD"] = str(args.lora_oracle_threshold)

    python = env_dir / "bin" / "python"
    if Path(sys.executable).resolve() != python.resolve():
        os.execve(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]], env)
    os.environ.update(env)

    import torch
    from libero.libero.benchmark import task_maps

    total_tasks = len(task_maps[args.suite])
    task_ids = args.task_ids if args.task_ids is not None else list(range(total_tasks))
    if len(set(task_ids)) != len(task_ids) or any(i < 0 or i >= total_tasks for i in task_ids):
        parser.error(f"task IDs must be unique and between 0 and {total_tasks - 1}")

    available = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    selected = args.devices or ([args.device] if args.device else available)
    if not selected:
        parser.error("no visible CUDA devices; specify --device to choose a device")
    if len(set(selected)) != len(selected) or any(device not in available for device in selected):
        parser.error(f"devices must be unique visible CUDA devices: {available}")

    selected = selected[:len(task_ids)]
    output_dir = repo_dir / "outputs" / "eval" / f"{datetime.now():%Y-%m-%d/%H-%M-%S-%f}_pi05_{args.suite}"
    output_dir.mkdir(parents=True)
    processes = []
    try:
        for index, device in enumerate(selected):
            assigned = task_ids[index::len(selected)]
            worker_dir = output_dir / device.replace(":", "_")
            worker_dir.mkdir()
            timing_path = worker_dir / "chunk_timings.csv"
            timing_path.write_text("task,episode,chunk_id,latency_ms\n")
            worker_env = env.copy()
            worker_env["FYP_CHUNK_TIMING_PATH"] = str(timing_path)
            visible = env.get("CUDA_VISIBLE_DEVICES")
            physical_devices = visible.split(",") if visible else [str(i) for i in range(len(available))]
            physical_device = physical_devices[int(device.split(":")[1])].strip()
            if physical_device.isdigit():
                worker_env["MUJOCO_EGL_DEVICE_ID"] = physical_device
            command = [
                str(env_dir / "bin" / "lerobot-eval"),
                f"--policy.path={work_dir / 'model' / 'pi05_libero_finetuned_v044'}",
                f"--policy.device={device}",
                f"--policy.n_action_steps={args.n_action_steps}",
                "--env.type=libero",
                f"--env.task={args.suite}",
                f"--env.task_ids={json.dumps(assigned)}",
                f"--eval.n_episodes={args.episodes}",
                f"--eval.max_episodes_rendered={args.max_episodes_rendered}",
                "--eval.batch_size=1",
                f"--output_dir={worker_dir}",
            ]
            if args.save_failed_videos:
                command.append("--eval.save_failed_videos=true")
            if args.visual_cache_random_half_refresh:
                command.append("--policy.visual_cache_random_half_refresh=true")
            if use_ranked_cache:
                command.append("--policy.visual_cache_ranked_refresh=true")
                command.append(f"--policy.visual_cache_max_age={args.visual_cache_max_age}")
            if use_oracle:
                command.append(f"--policy.visual_cache_oracle_threshold={args.visual_cache_oracle_threshold}")
            if args.action_oracle_threshold is not None:
                command.append(f"--policy.action_oracle_threshold={args.action_oracle_threshold}")
            if args.no_compile or use_visual_cache or args.compare_lora_6:
                command.append("--policy.compile_model=false")
            if args.compare_lora_6:
                command.extend([
                    "--policy.shallow_lora=true",
                    "--policy.gradient_checkpointing=false",
                    "--policy.num_inference_steps=10",
                    f"--policy.shallow_lora_num_inference_steps={args.shallow_inference_steps}",
                ])
            log_path = output_dir / f"{device.replace(':', '_')}.log"
            print(f"{device}: tasks {assigned}, log: {log_path}", flush=True)
            with log_path.open("w") as log:
                processes.append(subprocess.Popen(command, cwd=repo_dir, env=worker_env, stdout=log, stderr=subprocess.STDOUT))
        results = [process.wait() for process in processes]
    except BaseException:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()
        raise

    if any(code != 0 for code in results):
        sys.exit(f"Evaluation failed on at least one device; check logs in {output_dir}")
    print(f"Evaluation complete. Results: {output_dir}")


if __name__ == "__main__":
    main()
