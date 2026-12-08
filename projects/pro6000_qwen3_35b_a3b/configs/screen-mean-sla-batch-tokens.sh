#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 || $# == 2 ]]
[[ "$1" =~ ^mean-sla-mtp3-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
baseline="$PWD/runs/$1"
control=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-bt16k
mode=points
if [[ $# == 2 ]]; then
  [[ "$2" =~ ^mean-sla-mtp3-bt16k-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
  previous="$PWD/runs/$2"
  mode=frontier
fi
out=$(mktemp -d "$PWD/runs/mean-sla-bt16k-$mode-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Batch-token $mode evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
head -1 "$baseline/runner.sha256" | sha256sum -c -
test -s "$baseline/frontier/summary.json"
sha256sum "$baseline/frontier/summary.json" benchmarks/mean-sla-batch-points.py >"$out/protocol.sha256"
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
docker inspect "$control" >"$out/current-control.json"
python3 - "$baseline/container.json" "$out/current-control.json" <<'PY'
import json
import sys
from pathlib import Path

baseline, live = [json.loads(Path(path).read_text())[0] for path in sys.argv[1:]]
if any(baseline[key] != live[key] for key in ("Id", "Image", "Config")):
    raise SystemExit("The active control differs from the measured baseline")
PY
if [[ "$mode" == frontier ]]; then
  test -s "$previous/frontier/matched-points.json"
  test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = false
  python3 - "$previous/container.json" "$(docker inspect --format '{{.Id}}' "$candidate")" <<'PY'
import json
import sys
from pathlib import Path

if json.loads(Path(sys.argv[1]).read_text())[0]["Id"] != sys.argv[2]:
    raise SystemExit("Candidate container differs from the screened one")
PY
else
  if docker inspect "$candidate" >/dev/null 2>&1; then
    echo "Batch-token candidate container already exists" >&2
    exit 1
  fi
  export QWEN_IMAGE
  QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$control")
  grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
  sed -e 's/^NAME=qwen4-pro6000-gpu0$/NAME=qwen4-pro6000-gpu0-bt16k/' \
      -e 's/--max-model-len auto /--max-model-len auto --max-num-batched-tokens 16384 /' \
      configs/serve-qwen4-gpu0.sh >"$out/serve.sh"
  grep -Fq 'NAME=qwen4-pro6000-gpu0-bt16k' "$out/serve.sh"
  grep -Fq -- '--max-num-batched-tokens 16384' "$out/serve.sh"
  diff -u configs/serve-qwen4-gpu0.sh "$out/serve.sh" >"$out/serve.diff" || test "$?" -eq 1
fi

restore() {
  local result=$?
  trap - EXIT
  if [[ -s "$out/container-id" ]]; then
    if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate")" == true ]]; then
      docker stop --timeout 30 "$candidate" >>"$out/restore.log" 2>&1 || result=1
    fi
    docker logs --timestamps "$candidate" >"$out/server.log" 2>&1 || true
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control")" != true ]]; then
    docker start "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}
trap restore EXIT
deadline=$((SECONDS+2400))
until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
  (( SECONDS < deadline )) || { echo "MTP3 restore did not become ready" >&2; exit 1; }
  sleep 10
done
docker stop --timeout 30 "$control" >"$out/control-stop.log"
deadline=$((SECONDS+90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory"; exit 1; }
  sleep 3
done
if [[ "$mode" == frontier ]]; then
  docker inspect --format '{{.Id}}' "$candidate" >"$out/container-id"
  docker start "$candidate" >"$out/candidate-start.log"
else
  bash "$out/serve.sh" >"$out/container-id"
fi
docker inspect "$candidate" >"$out/candidate-container.json"
python3 - "$out/current-control.json" "$out/candidate-container.json" <<'PY'
import json
import sys
from pathlib import Path

a, b = [json.loads(Path(path).read_text())[0] for path in sys.argv[1:]]
cmd = list(b["Config"]["Cmd"])
index = cmd.index("--max-num-batched-tokens")
if cmd[index + 1] != "16384":
    raise SystemExit("Unexpected candidate batch token budget")
del cmd[index:index + 2]
if cmd != a["Config"]["Cmd"] or any(a[k] != b[k] for k in ("Image", "Mounts")):
    raise SystemExit("An unrelated serving argument changed")
if any(a["Config"][k] != b["Config"][k] for k in ("Env", "Entrypoint")):
    raise SystemExit("Candidate runtime environment changed")
PY
MEAN_SLA_BATCH_TOKENS=16384 MEAN_SLA_BATCH_MODE="$mode" MEAN_SLA_INHERIT_LOCK=1 \
  bash configs/run-mean-sla-frontier.sh 2>&1 | tee "$out/candidate.log"
