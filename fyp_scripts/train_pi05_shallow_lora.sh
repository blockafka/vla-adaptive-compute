#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
work_dir="$(cd -- "$script_dir/../.." && pwd)"
env_dir="$work_dir/env/lerobot-pi05"
dataset_root="$work_dir/data/libero_lerobot"
export HF_HOME="${HF_HOME:-$work_dir/model/huggingface}"

# 本机 NCCL 使用 InfiniBand 通道会崩溃，单机训练改用其他通信方式。
export NCCL_IB_DISABLE=1

# 每张卡各加载一份模型；batch_size 是每张卡的批大小。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
batch_size="${BATCH_SIZE:-6}"

depth="${1:-6}"
case "$depth" in
  3)
    job_name=pi05_shallow_lora_3layers
    batch_size="${BATCH_SIZE:-14}"
    source_adapter="${SHALLOW_LORA_SOURCE:-$work_dir/lerobot/outputs/train/pi05_shallow_lora_20261224_162819/checkpoints/171000/pretrained_model}"
    if [[ ! "$batch_size" =~ ^[1-9][0-9]*$ ]]; then
      echo "BATCH_SIZE 必须是正整数" >&2
      exit 1
    fi
    total_frames="$("$env_dir/bin/python" - "$dataset_root/meta/info.json" <<'PY'
import json
import sys
from pathlib import Path

info = json.loads(Path(sys.argv[1]).read_text())
print(info["total_frames"])
PY
    )"
    global_batch_size=$((batch_size * ${#gpus[@]}))
    # 按 15 个 epoch 覆盖的样本数换算优化步数，向上取整。
    steps="${STEPS:-$(((15 * total_frames + global_batch_size - 1) / global_batch_size))}"
    warmup_steps=$((steps / 40))
    save_freq=$(((steps + 2) / 3))
    ;;
  6)
    job_name=pi05_shallow_lora_6layers
    steps="${STEPS:-171000}"
    warmup_steps=4275
    save_freq=57000
    ;;
  *) echo "用法：bash $0 [3|6]" >&2; exit 1 ;;
esac

output_dir="${OUTPUT_DIR:-$work_dir/lerobot/outputs/train/${job_name}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname -- "$output_dir")"
echo "训练日志：${output_dir}.log"

if [[ "$depth" == 3 ]]; then
  policy_path="${output_dir}_init"
  if [[ ! -d "$policy_path" ]]; then
    "$env_dir/bin/python" "$script_dir/init_pi05_shallow_lora.py" "$source_adapter" "$policy_path"
  fi
  training_args=(
    --policy.use_peft=true
    --policy.shallow_lora_num_inference_steps=1
  )
else
  policy_path="$work_dir/model/pi05_libero_finetuned_v044"
  training_args=(
    --peft.method_type=LORA
    --peft.rank_pattern='{"q_proj":512,"k_proj":128,"v_proj":128,"o_proj":512,"gate_proj":256,"up_proj":256,"down_proj":256}'
    --peft.alpha_pattern='{"q_proj":1024,"k_proj":256,"v_proj":256,"o_proj":1024,"gate_proj":512,"up_proj":512,"down_proj":512}'
  )
fi

"$env_dir/bin/torchrun" --standalone --nproc-per-node="${#gpus[@]}" \
  "$env_dir/bin/lerobot-train" \
  --dataset.repo_id=lerobot/libero \
  --dataset.root="$dataset_root" \
  --policy.path="$policy_path" \
  --policy.shallow_lora=true \
  --policy.shallow_lora_depth="$depth" \
  --policy.gradient_checkpointing=false \
  --policy.compile_model=false \
  --policy.optimizer_lr=2.5e-5 \
  --policy.scheduler_warmup_steps="$warmup_steps" \
  --policy.scheduler_decay_steps="$steps" \
  --policy.scheduler_decay_lr=2.5e-6 \
  --policy.push_to_hub=false \
  "${training_args[@]}" \
  --batch_size="$batch_size" \
  --steps="$steps" \
  --log_freq="${LOG_FREQ:-200}" \
  --save_checkpoint="${SAVE_CHECKPOINT:-true}" \
  --save_freq="$save_freq" \
  --output_dir="$output_dir" \
  --job_name="$job_name" 2>&1 | tee -a "${output_dir}.log"
