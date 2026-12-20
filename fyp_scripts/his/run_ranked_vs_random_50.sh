#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "开始：排序刷新 50%"
bash "$script_dir/eval_pi05_4gpus.sh" --visual-cache-ranked-refresh --visual-cache-max-age 100000

echo "开始：随机刷新 50%"
bash "$script_dir/eval_pi05_4gpus.sh" --visual-cache-random-half-refresh

echo "两组评测均已完成"
