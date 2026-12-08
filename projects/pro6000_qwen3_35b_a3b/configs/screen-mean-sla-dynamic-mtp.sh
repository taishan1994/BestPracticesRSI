#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-moe-triton-limit-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
reference="$PWD/runs/$1"
baseline=qwen4-pro6000-gpu0
control=qwen4-pro6000-gpu0-moe-triton
candidate=qwen4-pro6000-gpu0-dynamic-mtp
out=$(mktemp -d "$PWD/runs/mean-sla-dynamic-mtp-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Dynamic MTP evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
test "$(docker inspect --format '{{.State.Running}}' "$control")" = false
if docker inspect "$candidate" >/dev/null 2>&1; then
  echo "Dynamic MTP candidate already exists" >&2
  exit 1
fi
grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
grep -E '  benchmarks/(mean-sla-frontier|compare-mean-sla-frontiers)\.py$' "$reference/runner.sha256" | sha256sum -c -
docker inspect "$control" >"$out/control-container.json"
cp "$0" "$out/runner.sh"
sha256sum "$out/runner.sh" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py benchmarks/measure-dynamic-mtp.py >"$out/runner.sha256"
export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$control")
python3 - "$reference" "$out" "$candidate" <<'PY'
import json
import shlex
import sys
from pathlib import Path

reference, out = map(Path, sys.argv[1:3])
previous = json.loads((reference / "container.json").read_text())[0]
live = json.loads((out / "control-container.json").read_text())[0]
if any(previous[k] != live[k] for k in ("Id", "Image", "Config", "Mounts")):
    raise SystemExit("Expected the verified Triton control")
result = json.loads((reference / "limit-summary.json").read_text())
if result["selected"]["concurrency"] != 64 or result["selected"]["eligible"] != 3:
    raise SystemExit("Expected the verified C64 operating point")
cmd = live["Config"]["Cmd"]
old = cmd[cmd.index("--speculative-config") + 1]
spec = json.loads(old)
if spec != {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True}:
    raise SystemExit("Expected native fixed MTP3")
spec["num_speculative_tokens_per_batch_size"] = [[1, 48, 3], [49, 128, 2]]
new = shlex.quote(json.dumps(spec, separators=(",", ":")))
script = Path("configs/serve-qwen4-gpu0.sh").read_text()
assert script.count(shlex.quote(old)) == 1
script = script.replace(shlex.quote(old), new)
script = script.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={sys.argv[3]}\n")
script = script.replace("--max-model-len auto ", "--max-model-len auto --max-num-batched-tokens 16384 --moe-backend triton ")
(out / "serve.sh").write_text(script)
PY
bash -n "$out/serve.sh"

stop_if_running() {
  if [[ "$(docker inspect --format '{{.State.Running}}' "$1")" == true ]]; then
    docker stop --timeout 30 "$1"
  fi
}

restore() {
  local result=$?
  trap - EXIT
  stop_if_running "$control" >>"$out/restore.log" 2>&1 || result=1
  if docker inspect "$candidate" >/dev/null 2>&1; then
    stop_if_running "$candidate" >>"$out/restore.log" 2>&1 || result=1
  fi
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
  local service=$1 deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$service")" = true
    (( SECONDS < deadline )) || { echo "$service failed readiness" >&2; exit 1; }
    sleep 10
  done
}

measure() {
  local folder=$1
  mkdir -p "$folder"/{points,smoke}
  python3 quality/smoke_api.py "$folder/smoke" 2>&1 | tee "$folder/smoke.log"
  python3 -u benchmarks/measure-dynamic-mtp.py "$folder/points" "$2" 2>&1 | tee "$folder/bench.log"
}

trap restore EXIT
stop_if_running "$baseline" >"$out/baseline-stop.log"
await_idle
docker start "$control" >"$out/control-start.log"
await_ready "$control"
measure "$out/control" control
stop_if_running "$control" >"$out/control-stop.log"
await_idle
bash "$out/serve.sh" >"$out/container-id"
docker inspect "$candidate" >"$out/candidate-container.json"
python3 - "$out" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
a, b = (json.loads((root / f"{side}-container.json").read_text())[0]
        for side in ("control", "candidate"))
expected, actual = a["Config"]["Cmd"], list(b["Config"]["Cmd"])
i = actual.index("--speculative-config") + 1
spec = json.loads(actual[i])
if spec.pop("num_speculative_tokens_per_batch_size") != [[1, 48, 3], [49, 128, 2]]:
    raise SystemExit("Unexpected dynamic MTP schedule")
if spec != json.loads(expected[i]):
    raise SystemExit("A native MTP option changed")
actual[i] = expected[i]
if (expected != actual or any(a[k] != b[k] for k in ("Image", "Mounts"))
        or a["Config"]["Entrypoint"] != b["Config"]["Entrypoint"]
        or sorted(a["Config"]["Env"]) != sorted(b["Config"]["Env"])
        or a["HostConfig"]["DeviceRequests"] != b["HostConfig"]["DeviceRequests"]):
    raise SystemExit("Unrelated runtime change in dynamic MTP pair")
PY
await_ready "$candidate"
measure "$out/candidate" candidate
python3 benchmarks/measure-dynamic-mtp.py "$out" report
echo "Dynamic MTP comparison: $out/comparison.json"
