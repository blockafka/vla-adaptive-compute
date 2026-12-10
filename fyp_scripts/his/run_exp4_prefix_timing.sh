#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
python="$repo_dir/../env/lerobot-pi05/bin/python"
gpu=${1:-0}
output="$repo_dir/outputs/analysis/$(date +%Y%m%d_%H%M%S)_exp4"

if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    echo '请先取消 CUDA_VISIBLE_DEVICES，确保 GPU 编号与 nvidia-smi 一致。' >&2
    exit 1
fi
uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader,nounits)
processes=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
if awk -F, -v uuid="$uuid" '$1 == uuid { found=1 } END { exit !found }' <<< "$processes"; then
    echo "GPU $gpu 已有计算进程，请选择空闲 GPU。" >&2
    exit 1
fi
mkdir -p "$output"
echo "GPU $gpu；运行日志：$output"
for suite in libero_spatial libero_10 libero_10 libero_spatial; do
    run_id=$(date +%Y%m%d_%H%M%S_%N)
    echo "开始 $suite，任务 0 和 1"
    "$python" "$script_dir/measure_pi05_prefix.py" --suite "$suite" --device "cuda:$gpu" \
        2>&1 | tee "$output/${run_id}_${suite}.log"
done
