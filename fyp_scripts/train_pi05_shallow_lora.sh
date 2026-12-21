#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
work_dir="$(cd -- "$script_dir/../.." && pwd)"
env_dir="$work_dir/env/lerobot-pi05"
export HF_HOME="${HF_HOME:-$work_dir/model/huggingface}"
# 本机 NCCL 使用 InfiniBand 通道会崩溃，单机训练改用其他通信方式。
export NCCL_IB_DISABLE=1

# 每张卡各加载一份模型；batch_size 是每张卡的批大小。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
batch_size="${BATCH_SIZE:-3}"
steps="${STEPS:-12000}"
output_dir="${OUTPUT_DIR:-$work_dir/lerobot/outputs/train/pi05_shallow_lora_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname -- "$output_dir")"
echo "训练日志：${output_dir}.log"

# LIBERO Object：把橙汁放进篮子，数据集 task_index=20 的全部 45 条轨迹。
episodes='[807,829,832,835,837,848,854,866,870,880,898,923,926,979,1013,1041,1043,1044,1045,1046,1047,1049,1050,1073,1084,1093,1094,1114,1121,1122,1139,1146,1155,1157,1159,1160,1172,1173,1175,1177,1197,1200,1207,1218,1227]'

"$env_dir/bin/torchrun" --standalone --nproc-per-node="${#gpus[@]}" \
  "$env_dir/bin/lerobot-train" \
  --dataset.repo_id=lerobot/libero \
  --dataset.root="$work_dir/data/libero_lerobot" \
  --dataset.episodes="$episodes" \
  --policy.path="$work_dir/model/pi05_libero_finetuned_v044" \
  --policy.shallow_lora=true \
  --policy.gradient_checkpointing=false \
  --policy.compile_model=false \
  --policy.push_to_hub=false \
  --peft.method_type=LORA \
  --peft.r=128 \
  --peft.lora_alpha=256 \
  --batch_size="$batch_size" \
  --steps="$steps" \
  --save_freq=2000 \
  --output_dir="$output_dir" \
  --job_name=pi05_shallow_lora 2>&1 | tee -a "${output_dir}.log"
