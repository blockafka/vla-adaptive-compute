#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$script_dir")"
train_dir="$repo_dir/outputs/train/pi05_shallow_lora_20261219_170701"
log_path="$repo_dir/outputs/eval/lora_checkpoints_$(date +%Y%m%d_%H%M%S).log"

shopt -s nullglob
checkpoints=("$train_dir"/checkpoints/[0-9]*/pretrained_model)
if ((${#checkpoints[@]} == 0)); then
  echo "没有找到 LoRA checkpoint：$train_dir/checkpoints" >&2
  exit 1
fi

mkdir -p "$(dirname -- "$log_path")"
for checkpoint in "${checkpoints[@]}"; do
  if [[ ! -f "$checkpoint/adapter_config.json" || ! -f "$checkpoint/adapter_model.safetensors" ]]; then
    echo "checkpoint 不完整：$checkpoint" >&2
    exit 1
  fi
  echo "正在测试：$checkpoint" | tee -a "$log_path"
  bash "$script_dir/eval_pi05_4gpus.sh" \
    --suite libero_object \
    --task-ids 9 \
    --episodes 5 \
    --max-episodes-rendered 1 \
    --compare-lora "$checkpoint" 2>&1 | tee -a "$log_path"
done
echo "测试完成，日志：$log_path"
