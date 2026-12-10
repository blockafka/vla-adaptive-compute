#!/usr/bin/env python3
"""在指定时间范围内等待四张 GPU 空闲，然后执行一次命令。"""

import subprocess
import time
from datetime import datetime

# 按本机时间填写；命令在运行本脚本时所在的目录执行。
START_TIME = "2026-12-10 11:00:00"
END_TIME = "2026-12-10 23:00:00"
COMMAND = "bash /home/fyp/work/iros2027/work/lerobot/fyp_scripts/run_ranked_vs_random_50.sh"

def four_gpus_idle():
    gpu_output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    gpus = {}
    for line in gpu_output.splitlines():
        index, uuid = line.split(",", 1)
        gpus[index.strip()] = uuid.strip()
    if not all(str(index) in gpus for index in range(4)):
        raise RuntimeError("没有找到 GPU 0、1、2、3")

    process_output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    target_uuids = {gpus[str(index)] for index in range(4)}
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
            busy_processes = four_gpus_idle()
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError) as error:
            print(f"查询 GPU 失败，本次不启动：{error}", flush=True)
        else:
            if not busy_processes:
                if datetime.now() >= end:
                    break
                print(f"{datetime.now():%F %T} 四张卡空闲，开始执行：{COMMAND}", flush=True)
                return subprocess.call(COMMAND, shell=True, executable="/bin/bash")
            print(f"{datetime.now():%F %T} GPU 仍有计算进程：{busy_processes}", flush=True)

        remaining = (end - datetime.now()).total_seconds()
        if remaining > 0:
            time.sleep(min(600, remaining))

    print("已超过结束时间，未启动命令。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
