#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
checkpoint="$repo_dir/outputs/train/pi05_shallow_lora_20261221_155541/checkpoints/012000/pretrained_model"
log_path="$repo_dir/outputs/eval/lora_checkpoints_$(date +%Y%m%d_%H%M%S).log"

if [[ ! -f "$checkpoint/adapter_config.json" || ! -f "$checkpoint/adapter_model.safetensors" ]]; then
  echo "最终 checkpoint 尚未保存或不完整：$checkpoint" >&2
  exit 1
fi

mkdir -p "$(dirname -- "$log_path")"
echo "正在测试：$checkpoint，去噪步数：1" | tee -a "$log_path"
bash "$repo_dir/fyp_scripts/eval_pi05_4gpus.sh" \
  --suite libero_object \
  --task-ids 9 \
  --episodes 5 \
  --max-episodes-rendered 1 \
  --compare-lora "$checkpoint" \
  --shallow-inference-steps 1 "$@" 2>&1 | tee -a "$log_path"
echo "测试完成，日志：$log_path"
