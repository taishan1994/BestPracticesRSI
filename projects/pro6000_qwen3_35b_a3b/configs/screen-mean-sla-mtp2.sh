#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-mtp3-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
baseline="$PWD/runs/$1"
control=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-mtp2
out=$(mktemp -d "$PWD/runs/mean-sla-mtp2-screen-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Mean SLA candidate evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 7200 9
head -1 "$baseline/runner.sha256" | sha256sum -c -
docker inspect "$control" "$candidate" >"$out/services.json"
python3 - "$baseline" "$out/services.json" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root / "frontier/summary.json").read_text())
if [row["output_tokens"] for row in summary] != [1, 1024]:
    raise SystemExit("Expected both complete baseline searches")
if any(not row["valid"] for scene in summary for row in scene["tested"]):
    raise SystemExit("Invalid baseline cell")
baseline = json.loads((root / "container.json").read_text())[0]
a, b = json.loads(Path(sys.argv[2]).read_text())
if a["Id"] != baseline["Id"] or a["Image"] != b["Image"]:
    raise SystemExit("Control identity or image differs")
if not a["State"]["Running"] or b["State"]["Running"]:
    raise SystemExit("Expected only the verified control running")
for key in ("Env", "Entrypoint"):
    if a["Config"][key] != b["Config"][key]:
        raise SystemExit(f"Service configuration differs: {key}")
for key in ("Mounts",):
    if a[key] != b[key]:
        raise SystemExit(f"Service configuration differs: {key}")
for key in ("DeviceRequests", "PortBindings", "Privileged", "IpcMode", "ShmSize"):
    if a["HostConfig"][key] != b["HostConfig"][key]:
        raise SystemExit(f"Docker configuration differs: {key}")
def normalized(container):
    args = list(container["Config"]["Cmd"])
    position = args.index("--speculative-config") + 1
    spec = json.loads(args[position])
    depth = spec.pop("num_speculative_tokens")
    args[position] = spec
    return depth, args
old, new = normalized(a), normalized(b)
if old[0] != 3 or new[0] != 2 or old[1] != new[1]:
    raise SystemExit("Expected only the MTP depth to differ")
PY

restore() {
  local result=$?
  trap - EXIT
  if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate")" == true ]]; then
    docker stop --timeout 30 "$candidate" >>"$out/restore.log" 2>&1 || result=1
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control")" != true ]]; then
    docker start "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}
trap restore EXIT
docker stop --timeout 30 "$control" >"$out/control-stop.log"
deadline=$((SECONDS+90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory"; exit 1; }
  sleep 3
done
docker start "$candidate" >"$out/candidate-start.log"
MEAN_SLA_MTP_DEPTH=2 MEAN_SLA_INHERIT_LOCK=1 \
  bash configs/run-mean-sla-frontier.sh 2>&1 | tee "$out/candidate.log"
