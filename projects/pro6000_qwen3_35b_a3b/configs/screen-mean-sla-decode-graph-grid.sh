#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ( $# == 1 || $# == 2 ) && "$1" =~ ^mean-sla-moe-triton-upper-frontier-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
reference="$PWD/runs/$1"
baseline=qwen4-pro6000-gpu0
control=qwen4-pro6000-gpu0-moe-triton
candidate=qwen4-pro6000-gpu0-decode-graph-grid
if [[ $# == 2 ]]; then
  [[ "$2" =~ ^mean-sla-decode-graph-grid-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
  out="$PWD/runs/$2"
  startup_snapshot="$out/candidate-resumed-startup.log"
else
  out=$(mktemp -d "$PWD/runs/mean-sla-decode-graph-grid-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
  startup_snapshot="$out/candidate-startup.log"
fi
echo "Decode CUDA Graph grid evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
test "$(docker inspect --format '{{.State.Running}}' "$control")" = false
if [[ $# == 2 ]]; then
  test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = false
  test ! -e "$out/candidate"
  test ! -e "$out/comparison.json"
  test -s "$out/candidate-startup.log"
  sha256sum -c "$out/runner.sha256"
else
  if docker inspect "$candidate" >/dev/null 2>&1; then
    echo "Decode graph grid candidate already exists" >&2
    exit 1
  fi
fi
sed -n '2,3p' "$reference/runner.sha256" | sha256sum -c -
grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$control")
if [[ $# == 1 ]]; then
  docker inspect "$control" >"$out/control-container.json"
fi
python3 - "$reference/container.json" "$out/control-container.json" <<'PY'
import json
import sys
from pathlib import Path

previous, control = (json.loads(Path(path).read_text())[0] for path in sys.argv[1:])
if any(previous[key] != control[key] for key in ("Id", "Image", "Config", "Mounts")):
    raise SystemExit("Triton control differs from the verified container")
PY
if [[ $# == 2 ]]; then
  cp "$0" "$out/resume-runner.sh"
  sha256sum "$out/resume-runner.sh" >"$out/resume-runner.sha256"
  docker inspect "$control" "$candidate" >"$out/resume-containers.json"
  python3 - "$out" <<'PY'
import json
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
current = json.loads((root / "resume-containers.json").read_text())
for side, live in zip(("control", "candidate"), current, strict=True):
    recorded = json.loads((root / f"{side}-container.json").read_text())[0]
    if any(recorded[k] != live[k] for k in ("Id", "Image", "Mounts", "Config")):
        raise SystemExit(f"Cannot resume. The {side} container changed.")
folder = root / "control/points"
checked = json.loads((folder / "checked.json").read_text())
if checked["seed"] != 1011 or [row["concurrency"] for row in checked["points"]] != [66, 67]:
    raise SystemExit("Cannot resume without both original control cells")
validate = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["validate_point"]
for row in checked["points"]:
    validate(folder / f'o1024-c{row["concurrency"]}.json', row, 1024, "mean_tpot_ms", 30)
PY
else
  cp "$0" "$out/runner.sh"
  sha256sum "$out/runner.sh" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py >"$out/runner.sha256"
fi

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
  docker start "$baseline" >>"$out/restore.log" 2>&1 || result=1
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
    (( SECONDS < deadline )) || { echo "Service failed readiness: $service" >&2; exit 1; }
    sleep 10
  done
}

startup_log() {
  local service=$1 started
  started=$(docker inspect --format '{{.State.StartedAt}}' "$service")
  docker logs --timestamps --since "$started" "$service" 2>&1
}

measure() {
  local folder=$1
  mkdir -p "$folder"/{points,smoke}
  python3 quality/smoke_api.py "$folder/smoke" 2>&1 | tee "$folder/smoke.log"
  python3 -u - "$folder/points" <<'PY' | tee "$folder/bench.log"
import importlib.util
import json
import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("mean_sla_frontier", "benchmarks/mean-sla-frontier.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
benchmark.SEED = 1011
validate = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["validate_point"]
rows = []
for concurrency in (66, 67):
    row = benchmark.measure(folder, 1024, concurrency)
    validate(folder / f"o1024-c{concurrency}.json", row, 1024, "mean_tpot_ms", 30)
    rows.append(row)
(folder / "checked.json").write_text(json.dumps({"seed": benchmark.SEED, "points": rows}, indent=2) + "\n")
PY
}

trap restore EXIT
stop_if_running "$baseline" >>"$out/baseline-stop.log"
await_idle
if [[ $# == 1 ]]; then
docker start "$control" >"$out/control-start.log"
await_ready "$control"
startup_log "$control" >"$out/control-startup.log"
python3 - "$out" "$candidate" <<'PY'
import json
import re
import shlex
import sys
from pathlib import Path

root, name = Path(sys.argv[1]), sys.argv[2]
key = "decode_cudagraph_capture_request_sizes"
pattern = rf"'{key}': (\[[^\]]*\])"
sizes = re.findall(pattern, (root / "control-startup.log").read_text())
if len(sizes) != 1:
    raise SystemExit("Could not identify unique decode capture sizes")
old = json.loads(sizes[0])
if not {64, 68} <= set(old) or {65, 66, 67} & set(old):
    raise SystemExit("Expected request-count capture gap between C64 and C68")
new = sorted(old + [65, 66, 67])
config = json.dumps({key: new}, separators=(",", ":"))
(root / "capture-sizes.json").write_text(json.dumps({"control": old, "candidate": new}, indent=2) + "\n")
args = ["--max-num-batched-tokens", "16384", "--moe-backend", "triton", "--compilation-config", config]
serve = Path("configs/serve-qwen4-gpu0.sh").read_text()
serve = serve.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={name}\n")
serve = serve.replace("--max-model-len auto ", f"--max-model-len auto {shlex.join(args)} ")
(root / "serve.sh").write_text(serve)
PY
measure "$out/control"
stop_if_running "$control" >"$out/control-stop.log"
await_idle
bash "$out/serve.sh" >"$out/container-id"
docker inspect "$candidate" >"$out/candidate-container.json"
else
  docker start "$candidate" >"$out/candidate-resume.log"
fi
await_ready "$candidate"
startup_log "$candidate" >"$startup_snapshot"
python3 - "$out" "$startup_snapshot" <<'PY'
import json
import re
import sys
from pathlib import Path

root, snapshot = map(Path, sys.argv[1:])
control, candidate = [json.loads((root / f"{side}-container.json").read_text())[0]
                      for side in ("control", "candidate")]
command = list(candidate["Config"]["Cmd"])
position = command.index("--compilation-config")
key = "decode_cudagraph_capture_request_sizes"
sizes = json.loads((root / "capture-sizes.json").read_text())["candidate"]
if json.loads(command[position + 1]) != {key: sizes}:
    raise SystemExit("Unexpected explicit decode grid configuration")
del command[position:position + 2]
def env(container):
    items = [value.split("=", 1) for value in container["Config"]["Env"]]
    keys = {key for key, _ in items}
    if len(keys) != len(items):
        raise SystemExit("Duplicate environment variable names")
    return dict(items)


if (command != control["Config"]["Cmd"]
        or any(control[k] != candidate[k] for k in ("Image", "Mounts"))
        or control["Config"]["Entrypoint"] != candidate["Config"]["Entrypoint"]
        or env(control) != env(candidate)
        or control["HostConfig"]["DeviceRequests"] != candidate["HostConfig"]["DeviceRequests"]):
    raise SystemExit("The paired runtime differs beyond the decode graph grid")
engine_lines = "\n".join(line for line in snapshot.read_text().splitlines()
                         if "Initializing a V1 LLM engine" in line)
printed = re.findall(rf"'{key}': (\[[^\]]*\])", engine_lines)
if len(printed) != 1 or json.loads(printed[0]) != sizes:
    raise SystemExit("Candidate did not apply the expected decode capture sizes")
PY
measure "$out/candidate"
python3 - "$out" <<'PY'
import json
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
result = {"seed": 1011, "input_tokens": 8192, "output_tokens": 1024}
rows = []
for side in ("control", "candidate"):
    checked = json.loads((root / side / "points/checked.json").read_text())
    if checked["seed"] != result["seed"]:
        raise SystemExit("Pair seed mismatch")
    rows.append({row["concurrency"]: row for row in checked["points"]})
match = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["matched_points"]
result["matched_concurrency"] = match(*rows, "output_tok_s", "mean_tpot_ms")
(root / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"Decode graph grid comparison: {root / 'comparison.json'}")
PY
