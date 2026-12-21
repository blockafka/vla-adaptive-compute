#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$script_dir")"
work_dir="$(dirname -- "$repo_dir")"

"$work_dir/env/lerobot-pi05/bin/python" "$script_dir/score_pi05_expert_frames.py" \
  --all \
  --output "$repo_dir/outputs/eval/pi05_expert_frame_scores_all.jsonl"
