#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 0 ]]
control=qwen4-pro6000-gpu0
out=$(mktemp -d "$PWD/runs/gdn-state-dtype-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "GDN recurrent state dtype evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
image=$(docker inspect --format '{{.Config.Image}}' "$control")
[[ "$image" =~ @sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286$ ]]
docker inspect --format '{{json .Mounts}}' "$control" >"$out/mounts.json"
model=$(python3 - "$out/mounts.json" <<'PY'
import json
import sys
from pathlib import Path

mount, = [m for m in json.loads(Path(sys.argv[1]).read_text()) if m["Destination"] == "/model"]
if mount["RW"] or mount["Type"] != "bind":
    raise SystemExit("Expected the original read-only model bind")
print(mount["Source"])
PY
)
test -r "$model/config.json"
test -r "$model/model.safetensors.index.json"
cp "$0" "$out/runner.sh"
cp benchmarks/gdn-state-dtype-microbench.py "$out/client.py"
sha256sum "$out/"{runner.sh,client.py,mounts.json} "$model/config.json" "$model/model.safetensors.index.json" >"$out/sources.sha256"

restore() {
  local result=$?
  trap - EXIT
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control")" != true ]]; then
    docker start "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}
trap restore EXIT
docker stop --timeout 30 "$control" >"$out/control-stop.log"
deadline=$((SECONDS+90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
docker run --rm --pull=never --network none --gpus '"device=0"' --entrypoint python3 -v "$out:/evidence" -v "$model:/model:ro" "$image" /evidence/client.py /model /evidence/result.json.next >"$out/bench.log" 2>&1
python3 -m json.tool "$out/result.json.next" >/dev/null
mv "$out/result.json.next" "$out/result.json"
echo "GDN recurrent state dtype result: $out/result.json"
