#!/usr/bin/env bash
# Screen MTP2 against the frozen MTP3 matrix on the assigned physical GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -eq 2 && "$1" =~ ^baseline-[0-9]{8}T[0-9]{6}Z$ && "$2" =~ ^deployment-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
baseline_run="runs/$1"
deployment="runs/$2"
baseline=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-mtp2
out=$(mktemp -d "runs/mtp2-screen-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Screen evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 2400 9
python3 - "$baseline_run/summary.csv" <<'PY'
import csv
import re
import sys
from pathlib import Path
with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 9 or any(row["status"] != "valid" for row in rows):
    raise SystemExit("MTP3 baseline does not contain nine valid cells")
root = Path(sys.argv[1]).parent
third_position = []
for run in (1, 2, 3):
    log = (root / f"c1-run{run}" / "formal.log").read_text()
    values = re.findall(r"Position 2:\s+([0-9.]+)", log)
    if values:
        third_position.append(float(values[-1]))
print(f"MTP3 concurrency 1 third-position acceptance: {third_position}")
if len(third_position) != 3 or sum(value < 15 for value in third_position) < 2:
    raise SystemExit("Low third-position acceptance did not repeat in the control")
PY
sha256sum -c "$deployment/protocol.sha256" > "$out/baseline-protocol-verification.log"
test "$(docker inspect --format '{{.Id}}' "$baseline")" = "$(cat "$deployment/container-id")"
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
if docker container inspect "$candidate" >/dev/null 2>&1; then
  echo "An MTP2 container already exists" >&2
  exit 1
fi

export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$baseline")
[[ "$QWEN_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]
printf '%s\n' "$QWEN_IMAGE" >"$out/image"
printf '%s\n' "$baseline_run" >"$out/control-run"
# Generate the candidate from the exact launcher whose hash matched the control.
sed -e 's/^NAME=qwen4-pro6000-gpu0$/NAME=qwen4-pro6000-gpu0-mtp2/' \
    -e 's/"num_speculative_tokens":3/"num_speculative_tokens":2/' \
    configs/serve-qwen4-gpu0.sh >"$out/serve.sh"
grep -Fq 'NAME=qwen4-pro6000-gpu0-mtp2' "$out/serve.sh"
grep -Fq '"num_speculative_tokens":2' "$out/serve.sh"
diff -u configs/serve-qwen4-gpu0.sh "$out/serve.sh" >"$out/serve.diff" || test "$?" -eq 1

restore_control() {
  local status=$?
  trap - EXIT
  if [[ -n "$telemetry_pid" ]]; then
    kill "$telemetry_pid" 2>/dev/null || true
  fi
  if [[ -s "$out/container-id" ]]; then
    docker stop --time 30 "$candidate" >>"$out/cleanup.log" 2>&1 || true
    docker logs --timestamps "$candidate" >"$out/server.log" 2>&1 || true
  fi
  if (( control_stopped )); then
    if ! docker start "$baseline" >"$out/control-restore.log" 2>&1; then
      echo "Failed to restore control container; see $out/control-restore.log" >&2
      status=1
    fi
  fi
  exit "$status"
}
control_stopped=0
telemetry_pid=
trap restore_control EXIT
docker stop --time 30 "$baseline" >"$out/control-stop.log"
control_stopped=1
deadline=$((SECONDS + 90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
bash "$out/serve.sh" >"$out/container-id"
docker inspect "$candidate" >"$out/container.json"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry_pid=$!

deadline=$((SECONDS + 2400))
until curl --max-time 5 -fsS http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate")" != true ]] ||
     (( SECONDS >= deadline )); then
    echo "Candidate exited or readiness timed out" >&2
    exit 1
  fi
  sleep 15
done
mkdir "$out/smoke"
python3 quality/smoke_api.py "$out/smoke" | tee "$out/smoke.log"

# Preserve the original benchmark runner and use an isolated result root.
mkdir "$out/matrix"
sed "s|^RUNS=.*|RUNS=$PWD/$out/matrix|" configs/run-baseline-matrix.sh >"$out/matrix.sh"
# Resolve the existing summarizer from the same project root as the original runner.
sed -i 's|python3 "$(dirname "$0")/../benchmarks/|python3 "benchmarks/|' "$out/matrix.sh"
bash "$out/matrix.sh" 2>&1 | tee "$out/matrix.log"
echo "MTP2 screening matrix finished"