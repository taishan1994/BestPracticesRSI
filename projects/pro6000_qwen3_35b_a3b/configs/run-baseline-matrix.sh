#!/usr/bin/env bash
set -euo pipefail

IMAGE=${QWEN_IMAGE:-registry-1.docker.io/vllm/vllm-openai:qwen4}
BASE_URL=http://127.0.0.1:18000
MODEL=/home/gob001915/pro6000_qwen3_35b_a3b/models/Qwen4-35B-A3B-FP8
RUNS=/home/gob001915/pro6000_qwen3_35b_a3b/runs
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$RUNS/baseline-$STAMP"

docker image inspect "$IMAGE" >/dev/null
curl -fsS "$BASE_URL/v1/models" >/dev/null
mkdir -p "$OUT"

run_case() {
  local concurrency="$1" run="$2" prompts="$3"
  local run_dir="$OUT/c$concurrency-run$run"
  local seed=$((20261207 + run - 1))
  local warm_seed=$((seed + 1000))
  mkdir -p "$run_dir"

  echo "warmup c=$concurrency run=$run seed=$warm_seed"
  docker run --rm --network host -v "$MODEL:/model:ro" -v "$run_dir:/results" \
    --entrypoint vllm "$IMAGE" bench serve \
    --backend openai-chat --base-url "$BASE_URL" --endpoint /v1/chat/completions \
    --tokenizer /model --dataset-name random \
    --random-input-len 1024 --random-output-len 256 --random-range-ratio 0 --ignore-eos \
    --num-prompts 5 --max-concurrency "$concurrency" --seed "$warm_seed" \
    2>&1 | tee "$run_dir/warmup.log"

  echo "formal c=$concurrency run=$run seed=$seed prompts=$prompts"
  docker run --rm --network host -v "$MODEL:/model:ro" -v "$run_dir:/results" \
    --entrypoint vllm "$IMAGE" bench serve \
    --backend openai-chat --base-url "$BASE_URL" --endpoint /v1/chat/completions \
    --tokenizer /model --dataset-name random \
    --random-input-len 1024 --random-output-len 256 --random-range-ratio 0 --ignore-eos \
    --num-prompts "$prompts" --max-concurrency "$concurrency" --seed "$seed" \
    --metric-percentiles 50,95,99 --save-result --save-detailed --result-dir /results --result-filename result.json --metadata "workload_seed=$seed" \
    2>&1 | tee "$run_dir/formal.log"
}

for run in 1 2 3; do
  run_case 1 "$run" 50
done
for concurrency in 4 8; do
  for run in 1 2 3; do
    run_case "$concurrency" "$run" 100
  done
done

python3 "$(dirname "$0")/../benchmarks/summarize-vllm-baseline.py" "$OUT"
