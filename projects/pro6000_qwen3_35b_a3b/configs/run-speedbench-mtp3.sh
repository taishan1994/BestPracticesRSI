#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

data="$PWD/benchmarks/speed-bench"
model="$PWD/models/Qwen4-35B-A3B-FP8"
name=${SPEEDBENCH_SERVICE:-qwen4-pro6000-gpu0}
depth=${SPEEDBENCH_MTP_DEPTH:-3}
[[ "$depth" == 3 || "$depth" == 2 ]]
prep_pid="$1"
while [[ ! -s "$data/qualitative.sha256" ]]; do
  if ! ps -p "$prep_pid" -o args= | grep -Fq 'bash benchmarks/speed-bench/prepare-official.sh'; then
    [[ -s "$data/qualitative.sha256" ]] && break
    echo "Dataset preparation ended without a verified split; see runs/speedbench-prep.log" >&2
    exit 1
  fi
  sleep 20
done
(cd "$data" && sha256sum -c prep.sha256 qualitative.sha256)

dataset=$data
expected_prompts=880
run_prefix="speedbench-mtp$depth"
case "${SPEEDBENCH_SAMPLE:-full}" in
  full) ;;
  screen100)
    dataset="$data/screen100"
    (cd "$dataset" && sha256sum -c qualitative.sha256)
    expected_prompts=100
    run_prefix="$run_prefix-screen100"
    ;;
  *)
    echo "Unrecognized SPEEDBENCH_SAMPLE" >&2
    exit 2
    ;;
esac

if [[ "${SPEEDBENCH_INHERIT_LOCK:-0}" == 1 ]]; then
  [[ "$(readlink /proc/$$/fd/9)" == "$PWD/runs/gpu0-baseline.lock" ]]
  flock -n 9
else
  exec 9>runs/gpu0-baseline.lock
  flock -w 2400 9
fi
image=$(docker inspect --format '{{.Config.Image}}' "$name")
[[ "$image" =~ @sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286$ ]]
docker inspect --format '{{json .Config.Cmd}}' "$name" |
  python3 -c 'import json,sys; cmd=json.load(sys.stdin); assert json.loads(cmd[cmd.index("--speculative-config")+1])["num_speculative_tokens"] == int(sys.argv[1])' "$depth"
base=http://127.0.0.1:18000
curl -fsS --max-time 10 "$base/v1/models" >/dev/null
out=$(mktemp -d "$PWD/runs/$run_prefix-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Official-workload evidence: $out"
cp "$data/prep.sha256" "$data/prep-versions.txt" "$data/client-versions.txt" "$dataset/qualitative.sha256" "$out/"
if [[ "$expected_prompts" == 100 ]]; then
  cp "$dataset/selection.json" "$out/"
fi
docker inspect "$name" >"$out/container.json"
sha256sum "$0" >"$out/runner.sha256"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT

for concurrency in 1 4; do
  mkdir "$out/c$concurrency"
  docker run --rm --network host -v "$model:/model:ro" \
    -e PYTHONPATH=/bench-deps -v "$data/client-deps:/bench-deps:ro" \
    -v "$dataset:/dataset:ro" -v "$out/c$concurrency:/results" \
    --entrypoint vllm "$image" bench serve \
    --backend openai-chat --base-url "$base" --endpoint /v1/chat/completions \
    --model /model --tokenizer /model --dataset-name speed_bench \
    --speed-bench-dataset-subset qualitative --dataset-path /dataset \
    --num-prompts -1 --max-concurrency "$concurrency" --seed 0 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --speed-bench-output-len 4096 \
    --save-result --save-detailed --result-dir /results --result-filename result.json \
    --metric-percentiles 50,95,99 \
    2>&1 | tee "$out/c$concurrency/bench.log"
done
python3 benchmarks/speed-bench/summarize.py "$out" --expected-prompts "$expected_prompts" >"$out/summary.json.next"
mv "$out/summary.json.next" "$out/summary.json"
python3 - "$out/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    rows = json.load(stream)
for row in rows:
    print(f'C{row["concurrency"]}: {row["completed"]}/{row["requested"]} completed, '
          f'{row["failed"]} failed; service output {row["service_output_tok_s"]:.2f} tok/s')
if any(not row["all_requests_valid"] for row in rows):
    raise SystemExit("Some results failed eligibility checks; inspect summary.json")
PY
printf 'Validated official-workload summary: %s/summary.json\n' "$out"
