#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^speedbench-mtp3-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
control="$PWD/runs/$1"
name=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-mtp2
out=$(mktemp -d "$PWD/runs/speedbench-mtp2-pair100-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "MTP2 screen evidence: $out"
exec 9>runs/gpu0-baseline.lock
flock -w 28800 9
python3 - "$control/summary.json" <<'PY' | tee "$out/control-eligibility.log"
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text())
if [row["concurrency"] for row in rows] != [1,4] or not all(row["all_requests_valid"] for row in rows):
    raise SystemExit("Control must have completed both official workload cells")
third=[row["acceptance_by_position"][2] for row in rows]
print(f"Control third-position acceptance: {third}")
if min(third) >= 0.15:
    raise SystemExit("Low third-draft acceptance did not persist; review the next candidate")
PY
test "$(docker inspect --format '{{.State.Running}}' "$name")" = true
docker inspect "$name" >"$out/current-control.json"
python3 - "$control/container.json" "$out/current-control.json" <<'PY'
import json,sys
from pathlib import Path
a,b=(json.loads(Path(path).read_text())[0] for path in sys.argv[1:])
for key in ("Id","Image"):
    if a[key]!=b[key]:
        raise SystemExit(f"Control container {key} differs from the measured identity")
PY
cmp "$control/qualitative.sha256" benchmarks/speed-bench/qualitative.sha256
cmp "$control/client-versions.txt" benchmarks/speed-bench/client-versions.txt
sha256sum -c runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 >"$out/control-protocol.log"
if docker inspect "$candidate" >/dev/null 2>&1; then
  echo "Candidate container already exists" >&2
  exit 1
fi

wait_ready() {
  local service=$1 deadline=$((SECONDS+2400))
  until curl --max-time 5 -fsS http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    if [[ "$(docker inspect --format '{{.State.Running}}' "$service")" != true ]] ||
       (( SECONDS >= deadline )); then
      echo "$service stopped or readiness timed out" >&2
      return 1
    fi
    sleep 15
  done
}

docker restart --timeout 30 "$name" >"$out/control-restart.log"
wait_ready "$name"
mkdir "$out/control-smoke"
python3 quality/smoke_api.py "$out/control-smoke" 2>&1 | tee "$out/control-smoke.log"
SPEEDBENCH_SAMPLE=screen100 SPEEDBENCH_INHERIT_LOCK=1 \
  bash configs/run-speedbench-mtp3.sh 0 2>&1 | tee "$out/control-benchmark.log"
screen_control=$(sed -n 's/^Official-workload evidence: //p' "$out/control-benchmark.log")
[[ "$screen_control" == "$PWD"/runs/speedbench-mtp3-screen100-* && -s "$screen_control/summary.json" ]]

export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$name")
[[ "$QWEN_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]
sed -e 's/^NAME=qwen4-pro6000-gpu0$/NAME=qwen4-pro6000-gpu0-mtp2/' \
    -e 's/"num_speculative_tokens":3/"num_speculative_tokens":2/' \
    configs/serve-qwen4-gpu0.sh >"$out/serve.sh"
grep -Fq 'NAME=qwen4-pro6000-gpu0-mtp2' "$out/serve.sh"
grep -Fq '"num_speculative_tokens":2' "$out/serve.sh"
diff -u configs/serve-qwen4-gpu0.sh "$out/serve.sh" >"$out/serve.diff" || test "$?" -eq 1

control_stopped=0
restore_control() {
  local rc=$?
  trap - EXIT
  if [[ -s "$out/container-id" ]]; then
    docker stop --timeout 30 "$candidate" >>"$out/cleanup.log" 2>&1 || true
    docker logs --timestamps "$candidate" >"$out/server.log" 2>&1 || true
  fi
  if (( control_stopped )); then
    if ! docker start "$name" >"$out/control-restore.log" 2>&1; then
      echo "Control restore failed; see $out/control-restore.log" >&2
      rc=1
    fi
  fi
  exit "$rc"
}
trap restore_control EXIT
docker stop --timeout 30 "$name" >"$out/control-stop.log"
control_stopped=1
deadline=$((SECONDS+90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory"; exit 1; }
  sleep 3
done
bash "$out/serve.sh" >"$out/container-id"
wait_ready "$candidate"
mkdir "$out/smoke"
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
SPEEDBENCH_SAMPLE=screen100 SPEEDBENCH_SERVICE="$candidate" \
  SPEEDBENCH_MTP_DEPTH=2 SPEEDBENCH_INHERIT_LOCK=1 \
  bash configs/run-speedbench-mtp3.sh 0 2>&1 | tee "$out/benchmark.log"
run=$(sed -n 's/^Official-workload evidence: //p' "$out/benchmark.log")
[[ "$run" == "$PWD"/runs/speedbench-mtp2-screen100-* && -s "$run/summary.json" ]]
python3 benchmarks/speed-bench/compare.py "$screen_control" "$run" --expected-prompts 100 >"$out/comparison.json.next"
mv "$out/comparison.json.next" "$out/comparison.json"
printf 'MTP2 screening comparison: %s/comparison.json\n' "$out"
