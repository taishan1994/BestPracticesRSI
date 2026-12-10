#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/rsi-pro6000-kld"
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
exec 9>gpu0.lock
flock -n 9
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
test ! -e r250
nvidia-smi -i "$gpu" --query-gpu=timestamp,clocks.current.sm,clocks.current.memory --format=csv,nounits --loop-ms=5 > final-validation/r250-clock-samples.csv 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
bash final-validation/run_clock_observed.sh