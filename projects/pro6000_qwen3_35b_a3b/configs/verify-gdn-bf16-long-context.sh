#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-gdn-bf16-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
screen="$PWD/runs/$1"
baseline=qwen4-pro6000-gpu0
services=(qwen4-pro6000-gpu0-moe-triton qwen4-pro6000-gpu0-moe-triton-gdn-bf16)
sides=(control candidate)
out=$(mktemp -d "$PWD/runs/gdn-bf16-long-context-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "GDN BF16 long-context evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test -s "$screen/gpqa-comparison.json"
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
cp quality/long-context-recall.py "$out/client.py"
cp "$0" "$out/runner.sh"
sha256sum "$out/client.py" "$out/runner.sh" "$screen/comparison.json" "$screen/gpqa-comparison.json" >"$out/sources.sha256"
for i in 0 1; do
  docker inspect "${services[i]}" >"$out/${sides[i]}-container.json"
done
python3 - "$screen" "$out" <<'PY'
import json
import sys
from pathlib import Path

screen, out = map(Path, sys.argv[1:])
rows = json.loads((screen / "comparison.json").read_text())["matched"]
if not any(row["output_tokens"] == 1024 and row["candidate"]["eligible"]
           and row["throughput_change_pct"] > 0 for row in rows):
    raise SystemExit("Expected a measured BF16 decode throughput gain within the SLA")
for side in ("control", "candidate"):
    name = f"{side}-container.json"
    recorded, = json.loads((screen / name).read_text())
    live, = json.loads((out / name).read_text())
    if live["State"]["Running"] or any(live[key] != recorded[key] for key in ("Id", "Image", "Config", "Mounts")):
        raise SystemExit(f"Wrong service state or identity for {side}")
    if live["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
        raise SystemExit("Expected GPU 0")
PY

restore() {
  local result=$?
  trap - EXIT
  for service in "${services[@]}"; do
    if [[ "$(docker inspect --format '{{.State.Running}}' "$service")" == true ]]; then
      docker stop --timeout 30 "$service" >>"$out/restore.log" 2>&1 || result=1
    fi
  done
  if [[ "$(docker inspect --format '{{.State.Running}}' "$baseline")" != true ]]; then
    docker start "$baseline" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}

await_idle() {
  local deadline=$((SECONDS+90))
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
    sleep 3
  done
}

await_ready() {
  local name=$1 deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$name")" = true
    (( SECONDS < deadline )) || { echo "$name failed readiness" >&2; exit 1; }
    sleep 10
  done
}

trap restore EXIT
docker stop --timeout 30 "$baseline" >"$out/baseline-stop.log"
for i in 0 1; do
  side=${sides[i]}
  service=${services[i]}
  await_idle
  docker start "$service" >"$out/$side-start.log"
  await_ready "$service"
  python3 "$out/client.py" evaluate "$out/$side.jsonl"
  docker stop --timeout 30 "$service" >"$out/$side-stop.log"
done
python3 "$out/client.py" compare "$out/control.jsonl" "$out/candidate.jsonl" | tee "$out/comparison.json"
