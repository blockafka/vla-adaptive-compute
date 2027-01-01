#!/usr/bin/env python3
"""在指定时间范围内等待目标 GPU 空闲，然后执行一次命令。"""

import subprocess
import time
from datetime import datetime

GPU_IDS = ("0", "1")

# 按本机时间填写。
START_TIME = "2026-12-29 00:00:00"
END_TIME = "2026-12-29 23:00:00"
COMMAND = (
    "cd /home/fyp/work/iros2027/work/lerobot && "
    f"CUDA_VISIBLE_DEVICES={','.join(GPU_IDS)} bash fyp_scripts/eval_pi05_4gpus.sh "
    "--devices cuda:0 cuda:1 --episodes 5 "
    "--compare-lora-6 outputs/train/pi05_shallow_lora_20261224_162819/checkpoints/171000/pretrained_model "
    "--compare-lora-3 outputs/train/pi05_shallow_lora_3layers_20261228_003000/checkpoints/073250/pretrained_model "
    "--lora-oracle-threshold 0.10"
)


def busy_gpu_processes() -> list[str]:
    gpu_output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    gpus = {}
    for line in gpu_output.splitlines():
        index, uuid = line.split(",", 1)
        gpus[index.strip()] = uuid.strip()
    if not all(index in gpus for index in GPU_IDS):
        raise RuntimeError(f"没有找到目标 GPU {', '.join(GPU_IDS)}")

    process_output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    target_uuids = {gpus[index] for index in GPU_IDS}
    busy_processes = [
        line for line in process_output.splitlines()
        if line.split(",", 1)[0].strip() in target_uuids
    ]
    return busy_processes


def main():
    start = datetime.strptime(START_TIME, "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(END_TIME, "%Y-%m-%d %H:%M:%S")
    if start >= end or not COMMAND.strip():
        raise ValueError("请填写有效的开始时间、结束时间和命令")

    while datetime.now() < start:
        time.sleep(max(0, min(60, (start - datetime.now()).total_seconds())))

    while datetime.now() < end:
        try:
            busy_processes = busy_gpu_processes()
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError) as error:
            print(f"查询 GPU 失败，本次不启动：{error}", flush=True)
        else:
            if not busy_processes:
                if datetime.now() >= end:
                    break
                print(f"{datetime.now():%F %T} GPU {', '.join(GPU_IDS)} 空闲，开始执行：{COMMAND}", flush=True)
                return subprocess.call(COMMAND, shell=True, executable="/bin/bash")
            print(f"{datetime.now():%F %T} GPU 仍有计算进程：{busy_processes}", flush=True)

        remaining = (end - datetime.now()).total_seconds()
        if remaining > 0:
            time.sleep(min(600, remaining))

    print("已超过结束时间，未启动命令。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
