#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

python="$script_dir/../../env/lerobot-pi05/bin/python"
eval_script="$script_dir/eval_pi05_libero.py"

for arg in "$@"; do
  case "$arg" in
    --suite|--suite=*|-h|--help)
      exec "$python" "$eval_script" --devices cuda:0 cuda:1 cuda:2 cuda:3 "$@"
      ;;
  esac
done

for suite in libero_spatial libero_object libero_goal libero_10; do
  "$python" "$eval_script" --devices cuda:0 cuda:1 cuda:2 cuda:3 --suite "$suite" "$@"
done
