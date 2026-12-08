#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 2 && "$1" =~ ^gpqa-quality-prep-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ &&
  "$2" =~ ^mean-sla-moe-triton-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
prep="$PWD/runs/$1"
reference="$PWD/runs/$2"
baseline=qwen4-pro6000-gpu0
auto=qwen4-pro6000-gpu0-bt16k
triton=qwen4-pro6000-gpu0-moe-triton
out=$(mktemp -d "$PWD/runs/gpqa-moe-triton-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "GPQA Diamond paired evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
test "$(docker inspect --format '{{.State.Running}}' "$auto")" = false
test "$(docker inspect --format '{{.State.Running}}' "$triton")" = false
docker inspect "$auto" "$triton" >"$out/containers.json"
python3 - "$reference" "$out/containers.json" <<'PY'
import json
import sys
from pathlib import Path

folder, snapshot = map(Path, sys.argv[1:])
reference = json.loads((folder / "initial-containers.json").read_text())
current = json.loads(snapshot.read_text())
if len(reference) != 2 or len(current) != 2:
    raise SystemExit("Expected both measured runtime containers")
for expected, live in zip(reference, current):
    if any(expected[key] != live[key] for key in ("Id", "Image", "Config", "Mounts")):
        raise SystemExit("GPQA requires the verified 16,384-token Triton and auto containers")
    if live["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
        raise SystemExit("GPQA requires physical GPU 0")
PY
"$prep/venv/bin/python" -c 'from importlib.metadata import version; assert version("evalscope") == "1.14.1"'
cp "$0" "$out/runner.sh"
cp quality/gpqa-quality.py "$out/client.py"
cp "$prep/sample100/selection.json" "$out/selection.json"
sha256sum "$out/runner.sh" "$out/client.py" "$prep/sample100/train.jsonl" "$prep/pip-report.json" >"$out/sources.sha256"

stop_if_running() {
  if [[ "$(docker inspect --format '{{.State.Running}}' "$1")" == true ]]; then
    docker stop --timeout 30 "$1"
  fi
}

restore() {
  local result=$?
  trap - EXIT
  stop_if_running "$auto" >>"$out/restore.log" 2>&1 || result=1
  stop_if_running "$triton" >>"$out/restore.log" 2>&1 || result=1
  if [[ "$(docker inspect --format '{{.State.Running}}' "$baseline")" != true ]]; then
    docker start "$baseline" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}

run_side() {
  local label=$1 service=$2 deadline=$((SECONDS+90))
  mkdir "$out/$label" "$out/$label/smoke"
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
    sleep 3
  done
  docker start "$service" >"$out/$label/start.log"
  deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$service")" = true
    (( SECONDS < deadline )) || { echo "GPQA service failed readiness: $service" >&2; exit 1; }
    sleep 10
  done
  python3 quality/smoke_api.py "$out/$label/smoke" 2>&1 | tee "$out/$label/smoke.log"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$prep/venv/bin/python" "$out/client.py" evaluate "$prep/sample100" "$out/$label/evalscope" 2>&1 | tee "$out/$label/evalscope.log"
  stop_if_running "$service" >"$out/$label/stop.log"
}

trap restore EXIT
stop_if_running "$baseline" >"$out/baseline-stop.log"
run_side auto "$auto"
run_side triton "$triton"
python3 "$out/client.py" compare "$out/auto/evalscope" "$out/triton/evalscope" "$out/comparison.json"
echo "GPQA Diamond paired comparison: $out/comparison.json"
