#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: run-dynamo-image-profile.sh ROOT DEADLINE smoke|240|373}
deadline=${2:?Supply the lease deadline in ISO 8601}
point=${3:?Supply smoke, 240, or 373}
aiperf=/data/b300/rsi-k31-night-20261204/client/venv/bin/aiperf
model=/data/b300/models/Kimi-K3.1-Pro

case "$point" in
  smoke)
    concurrency=2
    duration=30
    phase_args=(--request-count 8 --export-level raw --no-export-outputs-json)
    ;;
  240|373)
    concurrency=$point
    duration=900
    phase_args=(--warmup-duration 60 --warmup-grace-period 30 --export-level records)
    ;;
  *)
    printf 'Expected smoke, 240, or 373, got %s\n' "$point" >&2
    exit 2
    ;;
esac

# Reserve time for warmup, draining, and export ahead of the lease cleanup.
remaining=$(( $(date -d "$deadline" +%s) - $(date +%s) - 300 ))
if (( remaining < duration + 240 )); then
  printf 'Insufficient time before lease cleanup to complete the profile\n' >&2
  exit 3
fi

exec 9>"$root/.agentx-driver.lock"
flock -n 9
run="$root/runs/dynamo-2p2d-multimodal/image-$point-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run"
printf '%s\n' "$run"
exec timeout --kill-after=15s "${remaining}s" "$aiperf" profile \
  --model moonshotai/Kimi-K3.1-Pro --endpoint-type chat --url http://127.0.0.1:28180 \
  --streaming --use-server-token-count --use-legacy-max-tokens \
  --tokenizer "$model" --tokenizer-trust-remote-code --random-seed 42 \
  --isl 2048 --isl-stddev 0 --osl 128 --osl-stddev 0 \
  --image-width-mean 512 --image-width-stddev 0 \
  --image-height-mean 512 --image-height-stddev 0 \
  --image-batch-size 1 --image-format jpeg --image-source noise \
  --extra-inputs '{"temperature":0}' \
  --concurrency "$concurrency" --benchmark-duration "$duration" \
  --benchmark-grace-period 30 --request-timeout-seconds 120 \
  --artifact-dir "$run" "${phase_args[@]}" >"$run/aiperf.log" 2>&1
