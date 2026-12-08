#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-gdn-bf16-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
decode="$PWD/runs/$1"
baseline=qwen4-pro6000-gpu0
services=(qwen4-pro6000-gpu0-moe-triton qwen4-pro6000-gpu0-moe-triton-gdn-bf16)
roles=(control candidate)
out=$(mktemp -d "$PWD/runs/gdn-bf16-prefill-verification-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "GDN BF16 Prefill evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
docker inspect "${services[@]}" >"$out/initial-containers.json"
python3 - "$decode" "$out" <<'PY'
import json
import sys
from pathlib import Path

decode, out = map(Path, sys.argv[1:])
expected = json.loads((decode / "initial-containers.json").read_text())
services = json.loads((out / "initial-containers.json").read_text())
if len(expected) != 2 or len(services) != 2:
    raise SystemExit("Expected two measured service containers")
for old, new in zip(expected, services, strict=True):
    if any(old[key] != new[key] for key in ("Id", "Image", "Config", "Mounts")):
        raise SystemExit("The Prefill service differs from its Decode counterpart")
    if new["State"]["Running"] or new["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
        raise SystemExit("Expected a stopped service assigned to GPU 0")
summary = json.loads((decode / "verification.json").read_text())
scenarios = summary["scenarios"]
if (summary["completed_pairs"] != 3 or {item["concurrency"] for item in scenarios} != {64, 66}
        or any({row["seed"] for row in scenario["pairs"]} != {1014, 1015, 1016} for scenario in scenarios)):
    raise SystemExit("Expected the three completed Decode pairs")
PY
cp "$0" "$out/runner.sh"
cp benchmarks/verify-gdn-bf16-prefill.py "$out/client.py"
sha256sum "$out/runner.sh" "$out/client.py" benchmarks/mean-sla-frontier.py \
  benchmarks/compare-mean-sla-frontiers.py "$decode/verification.json" >"$out/sources.sha256"

stop_if_running() {
  if [[ "$(docker inspect --format '{{.State.Running}}' "$1")" == true ]]; then
    docker stop --timeout 30 "$1"
  fi
}

restore() {
  local result=$?
  trap - EXIT
  for name in "${services[@]}"; do
    stop_if_running "$name" >>"$out/restore.log" 2>&1 || result=1
  done
  if [[ "$(docker inspect --format '{{.State.Running}}' "$baseline")" != true ]]; then
    docker start "$baseline" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}

measure() {
  local seed=$1 index=$2 name=${services[$2]} role=${roles[$2]}
  local folder="$out/seed-$seed/$role" deadline=$((SECONDS+90))
  mkdir -p "$folder/smoke"
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
    sleep 3
  done
  docker start "$name" >"$folder/start.log"
  deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$name")" = true
    (( SECONDS < deadline )) || { echo "$name failed readiness" >&2; exit 1; }
    sleep 10
  done
  docker inspect "$name" >"$folder/container.json"
  python3 quality/smoke_api.py "$folder/smoke" 2>&1 | tee "$folder/smoke.log"
  python3 -u benchmarks/verify-gdn-bf16-prefill.py measure "$folder" "$seed" | tee "$folder/bench.log"
  docker stop --timeout 30 "$name" >"$folder/stop.log"
}

trap restore EXIT
docker stop --timeout 30 "$baseline" >"$out/baseline-stop.log"
for seed in 1014 1015 1016; do
  first=0
  if [[ "$seed" == 1015 ]]; then first=1; fi
  measure "$seed" "$first"
  measure "$seed" "$((1-first))"
  python3 benchmarks/verify-gdn-bf16-prefill.py summarize "$out" --through-seed "$seed" >"$out/verification.json.next"
  mv "$out/verification.json.next" "$out/verification.json"
done
