#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $# == 1 && "$1" =~ ^speedbench-mtp2-pair100-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
screen="$PWD/runs/$1"
control_name=qwen4-pro6000-gpu0
candidate_name=qwen4-pro6000-gpu0-mtp2
out=$(mktemp -d "$PWD/runs/speedbench-mtp2-recheck100-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Reverse-order evidence: %s\n' "$out"

exec 9>runs/gpu0-baseline.lock
flock -w 7200 9
test -s "$screen/comparison.json"
read_run() {
  sed -n 's/^Official-workload evidence: //p' "$1"
}
previous_control=$(read_run "$screen/control-benchmark.log")
previous_candidate=$(read_run "$screen/benchmark.log")
[[ "$previous_control" == "$PWD"/runs/speedbench-mtp3-screen100-* ]]
[[ "$previous_candidate" == "$PWD"/runs/speedbench-mtp2-screen100-* ]]

for run in "$previous_control" "$previous_candidate"; do
  cmp "$run/qualitative.sha256" benchmarks/speed-bench/screen100/qualitative.sha256
  cmp "$run/client-versions.txt" benchmarks/speed-bench/client-versions.txt
done
docker inspect "$control_name" "$candidate_name" >"$out/preflight-containers.json"
python3 - "$out/preflight-containers.json" "$previous_control" "$previous_candidate" <<'PY'
import json
import sys
from pathlib import Path

current = json.loads(Path(sys.argv[1]).read_text())
for index, root in enumerate(sys.argv[2:]):
    measured = json.loads((Path(root) / "container.json").read_text())[0]
    if any(current[index][key] != measured[key] for key in ("Id", "Image", "Config")):
        raise SystemExit(f"Measured container or image changed: {root}")
    if current[index]["State"]["Running"] != (index == 0):
        raise SystemExit("Expected only the measured MTP3 service to be running")
PY

wait_ready() {
  local service=$1 deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    if [[ "$(docker inspect --format '{{.State.Running}}' "$service")" != true ]] ||
      (( SECONDS >= deadline )); then
      printf '%s failed to become ready\n' "$service" >&2
      return 1
    fi
    sleep 15
  done
}

run_leg() {
  local name=$1 depth=$2 deadline=$((SECONDS+90)) free_mib util
  while :; do
    IFS=, read -r free_mib util < <(nvidia-smi -i 0 \
      --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$free_mib" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] &&
      (( free_mib >= 90000 && util <= 5 )); then
      break
    fi
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle" >&2; return 1; }
    sleep 3
  done
  docker start "$name" >"$out/mtp$depth-start.log"
  wait_ready "$name"
  mkdir "$out/mtp$depth-smoke"
  python3 quality/smoke_api.py "$out/mtp$depth-smoke" 2>&1 | tee "$out/mtp$depth-smoke.log"
  SPEEDBENCH_SAMPLE=screen100 SPEEDBENCH_SERVICE="$name" \
    SPEEDBENCH_MTP_DEPTH="$depth" SPEEDBENCH_INHERIT_LOCK=1 \
    bash configs/run-speedbench-mtp3.sh 0 2>&1 | tee "$out/mtp$depth-benchmark.log"
}

restore_control() {
  local rc=$?
  trap - EXIT
  if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate_name")" == true ]]; then
    docker stop --timeout 30 "$candidate_name" >>"$out/cleanup.log" 2>&1 || rc=1
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control_name")" != true ]]; then
    docker start "$control_name" >>"$out/cleanup.log" 2>&1 || rc=1
  fi
  wait_ready "$control_name" >>"$out/cleanup.log" 2>&1 || rc=1
  exit "$rc"
}

wait_ready "$control_name"
trap restore_control EXIT
docker stop --timeout 30 "$control_name" >"$out/mtp3-stop.log"
run_leg "$candidate_name" 2
docker stop --timeout 30 "$candidate_name" >"$out/mtp2-stop.log"
run_leg "$control_name" 3
candidate=$(read_run "$out/mtp2-benchmark.log")
control=$(read_run "$out/mtp3-benchmark.log")
[[ "$candidate" == "$PWD"/runs/speedbench-mtp2-screen100-* && -s "$candidate/summary.json" ]]
[[ "$control" == "$PWD"/runs/speedbench-mtp3-screen100-* && -s "$control/summary.json" ]]
python3 benchmarks/speed-bench/compare.py "$control" "$candidate" --expected-prompts 100 >"$out/comparison.json.next"
mv "$out/comparison.json.next" "$out/comparison.json"
printf 'Reverse-order comparison: %s/comparison.json\n' "$out"
