#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 3 ]]
mode=$1
run_timestamp='[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+'
restore_name=qwen4-pro6000-gpu0
case "$mode" in
  bt16k)
    [[ "$2" =~ ^mean-sla-mtp3-$run_timestamp$ && "$3" =~ ^mean-sla-mtp3-bt16k-$run_timestamp$ ]]
    control=$restore_name; candidate=qwen4-pro6000-gpu0-bt16k
    ;;
  moe-triton)
    [[ "$2" =~ ^mean-sla-mtp3-bt16k-$run_timestamp$ && "$3" =~ ^mean-sla-mtp3-moe-triton-$run_timestamp$ ]]
    control=qwen4-pro6000-gpu0-bt16k; candidate=qwen4-pro6000-gpu0-moe-triton
    ;;
  gdn-bf16)
    [[ "$2" =~ ^mean-sla-gdn-bf16-$run_timestamp$ && "$3" =~ ^gdn-bf16-long-context-$run_timestamp$ ]]
    control=qwen4-pro6000-gpu0-moe-triton; candidate=qwen4-pro6000-gpu0-moe-triton-gdn-bf16
    ;;
  *) echo "Unsupported verification mode" >&2; exit 2 ;;
esac
control_run="$PWD/runs/$2"
candidate_run="$PWD/runs/$3"
out=$(mktemp -d "$PWD/runs/mean-sla-$mode-verification-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Paired verification evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
if [[ "$mode" == bt16k ]]; then
  python3 -B benchmarks/compare-mean-sla-frontiers.py "$control_run" "$candidate_run" --batch-budget \
    >"$out/frontier-comparison.json"
fi
test "$(docker inspect --format '{{.State.Running}}' "$restore_name")" = true
docker inspect "$control" "$candidate" >"$out/initial-containers.json"
python3 - "$out/initial-containers.json" "$control_run" "$candidate_run" "$mode" <<'PY'
import json
import sys
from pathlib import Path

current = json.loads(Path(sys.argv[1]).read_text())
mode = sys.argv[4]
left, right = map(Path, sys.argv[2:4])
snapshots = [left / "container.json", right / "container.json"]
if mode == "gdn-bf16":
    snapshots = [left / f"{side}-container.json" for side in ("control", "candidate")]
    quality = json.loads((left / "gpqa-comparison.json").read_text())
    if any(quality[side]["scored"] != 100 for side in ("control", "candidate")):
        raise SystemExit("Expected 100 paired GPQA answers on each side")
    long_context = json.loads((right / "comparison.json").read_text())
    if {row["length"]: row["cases"] for row in long_context} != {8192: 9, 32768: 9, 65536: 9}:
        raise SystemExit("Expected a complete paired long-context diagnostic")
    screening = json.loads((left / "comparison.json").read_text())["matched"]
    if not any(row["output_tokens"] == 1024 and row["candidate"]["eligible"]
               and row["throughput_change_pct"] > 0 for row in screening):
        raise SystemExit("Expected an eligible BF16 decode gain at screening")
    for actual, role in zip(current, ("control", "candidate"), strict=True):
        diagnostic, = json.loads((right / f"{role}-container.json").read_text())
        if any(actual[key] != diagnostic[key] for key in ("Id", "Image", "Config", "Mounts")):
            raise SystemExit("The long-context diagnostic used a different service")
for index, path in enumerate(snapshots):
    snapshot, = json.loads(path.read_text())
    if any(current[index][key] != snapshot[key] for key in ("Id", "Image", "Config", "Mounts")):
        raise SystemExit("The test containers do not match the measured runs")
    if current[index]["State"]["Running"] != (index == 0 and mode == "bt16k"):
        raise SystemExit("Unexpected service state before verification")
if mode == "moe-triton":
    a, b = current
    command = list(b["Config"]["Cmd"])
    i = command.index("--moe-backend")
    if command[i + 1] != "triton":
        raise SystemExit("Expected the screened Triton backend")
    del command[i:i + 2]
    if command != a["Config"]["Cmd"] or any(a[k] != b[k] for k in ("Image", "Mounts")):
        raise SystemExit("An unrelated serving parameter changed")
    if any(a["Config"][k] != b["Config"][k] for k in ("Env", "Entrypoint")):
        raise SystemExit("Runtime environment changed")
    if a["HostConfig"]["DeviceRequests"] != b["HostConfig"]["DeviceRequests"]:
        raise SystemExit("GPU assignment changed")
    runs = json.loads((Path(sys.argv[3]) / "frontier/pair-points.json").read_text())
    if runs["seed"] != 1003 or not all(row["eligible"] for row in runs["scenarios"].values()):
        raise SystemExit("Expected a valid screened Triton run")
PY
sha256sum benchmarks/mean-sla-frontier.py benchmarks/mean-sla-verify-pair.py \
  benchmarks/compare-mean-sla-frontiers.py benchmarks/summarize-mean-sla-verification.py "$0" >"$out/runner.sha256"
if [[ "$mode" == gdn-bf16 ]]; then
  sha256sum benchmarks/verify-gdn-bf16-pair.py "$control_run/gpqa-comparison.json" \
    "$candidate_run/comparison.json" >>"$out/runner.sha256"
  seeds=(1014 1015 1016)
else
  seeds=(1002 1003 1004)
fi

wait_ready() {
  local name=$1 deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$name")" = true
    (( SECONDS < deadline )) || { echo "$name failed to become ready" >&2; return 1; }
    sleep 10
  done
}

stop_if_running() {
  if [[ "$(docker inspect --format '{{.State.Running}}' "$1")" == true ]]; then
    docker stop --timeout 30 "$1"
  fi
}

restore() {
  local result=$?
  trap - EXIT
  stop_if_running "$candidate" >>"$out/restore.log" 2>&1 || result=1
  if [[ "$control" != "$restore_name" ]]; then
    stop_if_running "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$restore_name")" != true ]]; then
    docker start "$restore_name" >>"$out/restore.log" 2>&1 || result=1
  fi
  wait_ready "$restore_name" >>"$out/restore.log" 2>&1 || result=1
  exit "$result"
}

run_leg() {
  local seed=$1 role=$2 name=$control dir="$out/seed-$1/$2"
  if [[ "$role" == candidate ]]; then
    name=$candidate
  fi
  mkdir -p "$dir/smoke"
  if [[ "$control" != "$restore_name" ]]; then
    stop_if_running "$restore_name" >>"$dir/switch.log"
  fi
  stop_if_running "$control" >>"$dir/switch.log"
  stop_if_running "$candidate" >>"$dir/switch.log"
  local deadline=$((SECONDS+90))
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; return 1; }
    sleep 3
  done
  docker start "$name" >>"$dir/switch.log"
  wait_ready "$name"
  docker inspect "$name" >"$dir/container.json"
  python3 quality/smoke_api.py "$dir/smoke" 2>&1 | tee "$dir/smoke.log"
  printf 'Verification at seed %s, %s\n' "$seed" "$role"
  if [[ "$mode" == gdn-bf16 ]]; then
    python3 -u benchmarks/verify-gdn-bf16-pair.py measure "$dir/points" "$seed" 2>&1 | tee "$dir/bench.log"
  else
    python3 -u benchmarks/mean-sla-verify-pair.py "$dir/points" "$seed" 2>&1 | tee "$dir/bench.log"
  fi
}

checkpoint() {
  if [[ "$mode" == gdn-bf16 ]]; then
    python3 -B benchmarks/verify-gdn-bf16-pair.py summarize "$out" "$@" >"$out/verification.json.next"
  else
    python3 -B benchmarks/summarize-mean-sla-verification.py "$out" "$@" >"$out/verification.json.next"
  fi
  mv "$out/verification.json.next" "$out/verification.json"
}

wait_ready "$restore_name"
trap restore EXIT
run_leg "${seeds[0]}" control
run_leg "${seeds[0]}" candidate
checkpoint --allow-partial
run_leg "${seeds[1]}" candidate
run_leg "${seeds[1]}" control
checkpoint --allow-partial
run_leg "${seeds[2]}" control
run_leg "${seeds[2]}" candidate
checkpoint
printf 'Completed three verification pairs: %s\n' "$out"
