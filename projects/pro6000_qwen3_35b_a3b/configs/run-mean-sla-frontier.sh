#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${MEAN_SLA_INHERIT_LOCK:-0}" == 1 ]]; then
  [[ "$(readlink /proc/$$/fd/9)" == "$PWD/runs/gpu0-baseline.lock" ]]
  flock -n 9
else
  exec 9>runs/gpu0-baseline.lock
  flock -w 2400 9
fi
depth=${MEAN_SLA_MTP_DEPTH:-3}
batch=${MEAN_SLA_BATCH_TOKENS:-}
batch_mode=${MEAN_SLA_BATCH_MODE:-points}
name=qwen4-pro6000-gpu0
case "$depth" in
  3) ;;
  2) name+=-mtp2 ;;
  4) name+=-mtp4 ;;
  *) echo "Expected MTP depth of 2, 3 or 4" >&2; exit 2 ;;
esac
run_label="mtp$depth"
if [[ "$depth" == 4 ]]; then
  [[ "$batch:$batch_mode" == 16384:anchor ]]
elif [[ -n "$batch" ]]; then
  case "$batch:$batch_mode" in
    16384:points|16384:frontier) suffix=bt16k ;;
    24576:anchor) suffix=bt24k ;;
    16384:prefill-graph|16384:prefill-chunk4k|16384:prefill-autotune) suffix=$batch_mode ;;
    16384:moe-triton|16384:gdn-triton) suffix=$batch_mode ;;
    *) echo "Unsupported batch token run protocol" >&2; exit 2 ;;
  esac
  name+="-$suffix"
  run_label+="-$suffix"
fi
out=$(mktemp -d "$PWD/runs/mean-sla-$run_label-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Mean SLA $run_label evidence: $out"
docker inspect "$name" >"$out/container.json"
python3 - "$out/container.json" "$depth" "$batch" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    c = json.load(stream)[0]
if not c["State"]["Running"] or c["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
    raise SystemExit("Expected a running service on physical GPU 0")
args = c["Config"]["Cmd"]
if json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"] != int(sys.argv[2]):
    raise SystemExit("Unexpected MTP depth")
if sys.argv[3] and args[args.index("--max-num-batched-tokens") + 1] != sys.argv[3]:
    raise SystemExit("Unexpected batched token setting")
if not c["Config"]["Image"].endswith("@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"):
    raise SystemExit("Expected the pinned vLLM image")
PY
sha256sum benchmarks/mean-sla-frontier.py "$0" >"$out/runner.sha256"
if [[ -n "$batch" && "$batch_mode" == points ]]; then
  sha256sum benchmarks/mean-sla-batch-points.py >>"$out/runner.sha256"
elif [[ "$batch_mode" == anchor || "$batch_mode" == prefill-* || "$batch_mode" == *-triton ]]; then
  sha256sum benchmarks/mean-sla-verify-pair.py >>"$out/runner.sha256"
fi
deadline=$((SECONDS+2400))
until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  test "$(docker inspect --format '{{.State.Running}}' "$name")" = true
  (( SECONDS < deadline )) || { echo "$name was not ready before timeout" >&2; exit 1; }
  sleep 10
done
mkdir "$out/smoke"
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
python3 -u benchmarks/mean-sla-frontier.py "$out" --preflight 2>&1 | tee "$out/preflight.log"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
if [[ -n "$batch" && "$batch_mode" == points ]]; then
  python3 -u benchmarks/mean-sla-batch-points.py "$out/frontier" 2>&1 | tee "$out/frontier.log"
elif [[ "$batch_mode" == anchor || "$batch_mode" == prefill-* || "$batch_mode" == *-triton ]]; then
  curl -fsS --max-time 5 http://127.0.0.1:18000/metrics | sed -n '/^vllm:spec_decode_/p' >"$out/speculative-before.prom"
  python3 -u benchmarks/mean-sla-verify-pair.py "$out/frontier" 1003 2>&1 | tee "$out/frontier.log"
  curl -fsS --max-time 5 http://127.0.0.1:18000/metrics | sed -n '/^vllm:spec_decode_/p' >"$out/speculative-after.prom"
else
  python3 -u benchmarks/mean-sla-frontier.py "$out/frontier" 2>&1 | tee "$out/frontier.log"
fi
