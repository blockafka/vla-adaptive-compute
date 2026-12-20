#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$script_dir/../../env/lerobot-pi05/bin/python"
collector="$script_dir/collect_pi05_teacher.py"
output="$script_dir/../../data/pi05_teacher"
mkdir -p "$output/logs"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

pids=()
for gpu in 0 1 2 3; do
  log="$output/logs/gpu_${gpu}.log"
  printf '\n--- %s: starting GPU %s ---\n' "$(date '+%F %T')" "$gpu" >> "$log"
  "$python" -u "$collector" --device "cuda:$gpu" \
    --shard-index "$gpu" --num-shards 4 --output "$output/shard_$gpu" >> "$log" 2>&1 &
  pids+=("$!")
  printf 'GPU %s: PID %s, log %s\n' "$gpu" "${pids[-1]}" "$log"
done

trap 'kill "${pids[@]}" 2>/dev/null || true; wait || true; exit 130' INT TERM

status=0
for gpu in 0 1 2 3; do
  if wait "${pids[$gpu]}"; then
    printf 'GPU %s: finished\n' "$gpu"
  else
    printf 'GPU %s: failed; check %s/logs/gpu_%s.log\n' "$gpu" "$output" "$gpu" >&2
    status=1
  fi
done
exit "$status"
