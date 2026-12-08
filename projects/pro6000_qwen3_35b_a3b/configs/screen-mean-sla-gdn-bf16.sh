#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 0 ]]
baseline=qwen4-pro6000-gpu0
control=qwen4-pro6000-gpu0-moe-triton
candidate=qwen4-pro6000-gpu0-moe-triton-gdn-bf16
reference="$PWD/runs/mean-sla-moe-triton-limit-20261207T224727Z-KmDDXE"
operator="$PWD/runs/gdn-state-dtype-20261208T005154Z-uUEguq"
gpqa="$PWD/runs/gpqa-moe-triton-20261207T231641Z-rNArn0"
prep="$PWD/runs/gpqa-quality-prep-20261207T231013Z-IH8GRD"
out=$(mktemp -d "$PWD/runs/mean-sla-gdn-bf16-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "GDN BF16 service screen: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
test "$(docker inspect --format '{{.State.Running}}' "$control")" = false
if docker inspect "$candidate" >/dev/null 2>&1; then
  echo "GDN BF16 candidate already exists" >&2
  exit 1
fi
grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
grep -E '  benchmarks/(mean-sla-frontier|compare-mean-sla-frontiers)\.py$' "$reference/runner.sha256" | sha256sum -c -
printf '%s  %s\n' d3cdce09aac7646ddd1ad55541285cd17dcca954f7c5ef1852a59993e8cfad60 "$operator/result.json" | sha256sum -c -
docker inspect "$control" >"$out/control-container.json"
cp "$0" "$out/runner.sh"
sha256sum "$out/runner.sh" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py quality/gpqa-quality.py >"$out/runner.sha256"
export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$control")
python3 - "$reference" "$out" "$candidate" "$gpqa" <<'PY'
import json
import sys
from pathlib import Path

reference, out = map(Path, sys.argv[1:3])
recorded = json.loads((reference / "container.json").read_text())[0]
live = json.loads((out / "control-container.json").read_text())[0]
quality = json.loads((Path(sys.argv[4]) / "containers.json").read_text())[1]
if any(expected[k] != live[k] for expected in (recorded, quality)
       for k in ("Id", "Image", "Config", "Mounts")):
    raise SystemExit("Expected the verified Triton configuration and GPQA reference")
script = Path("configs/serve-qwen4-gpu0.sh").read_text()
script = script.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={sys.argv[3]}\n")
script = script.replace(
    "--max-model-len auto ",
    "--max-model-len auto --max-num-batched-tokens 16384 --moe-backend triton --mamba-ssm-cache-dtype bfloat16 ",
)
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
benchmark.SEED = 1013
verify = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
points = []
for output, concurrency in ((1, 8), (1024, 64), (1024, 66)):
    row = benchmark.measure(folder, output, concurrency)
    _, latency, bound = verify["SCENARIOS"][output]
    verify["validate_point"](folder / f"o{output}-c{concurrency}.json", row, output, latency, bound)
    points.append({"output_tokens": output, "metrics": row})
(folder / "checked.json").write_text(json.dumps({"seed": benchmark.SEED, "points": points}, indent=2) + "\n")
PY
}

trap restore EXIT
stop_if_running "$baseline" >"$out/baseline-stop.log"
await_idle
docker start "$control" >"$out/control-start.log"
await_ready "$control"
measure "$out/control"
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
i = actual.index("--mamba-ssm-cache-dtype")
if actual[i+1] != "bfloat16":
    raise SystemExit("Unexpected recurrent state dtype")
del actual[i:i+2]
if (expected != actual or any(a[k] != b[k] for k in ("Image", "Mounts"))
        or a["Config"]["Entrypoint"] != b["Config"]["Entrypoint"]
        or sorted(a["Config"]["Env"]) != sorted(b["Config"]["Env"])
        or a["HostConfig"]["DeviceRequests"] != b["HostConfig"]["DeviceRequests"]):
    raise SystemExit("Unexpected unrelated runtime difference")
PY
await_ready "$candidate"
docker logs --timestamps "$candidate" >"$out/candidate-startup.log" 2>&1
measure "$out/candidate"
python3 - "$out" <<'PY'
import json
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
compare = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
points = []
for side in ("control","candidate"):
    checked = json.loads((root/side/"points/checked.json").read_text())
    if checked["seed"] != 1013:
        raise SystemExit("Performance pair seed mismatch")
    rows = {(p["output_tokens"], p["metrics"]["concurrency"]): p["metrics"] for p in checked["points"]}
    if rows.keys() != {(1,8),(1024,64),(1024,66)}:
        raise SystemExit("Expected every fixed-length point")
    points.append(rows)
reports = []
for length,c in sorted(points[0]):
    throughput,latency,_ = compare["SCENARIOS"][length]
    old,new = (rows[length,c] for rows in points)
    paired, = compare["matched_points"]({c:old},{c:new},throughput,latency)
    reports.append({"output_tokens":length,**paired})
payload = {"seed":1013,"input_tokens":8192,"matched":reports}
(root/"comparison.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
PY
echo "GDN BF16 service comparison: $out/comparison.json"
if python3 - "$out/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())["matched"]
sys.exit(0 if any(r["output_tokens"] == 1024 and r["candidate"]["eligible"]
                  and r["throughput_change_pct"] > 0 for r in rows) else 1)
PY
then
  cp quality/gpqa-quality.py "$out/gpqa-client.py"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$prep/venv/bin/python" "$out/gpqa-client.py" evaluate "$prep/sample100" "$out/gpqa-bf16" 2>&1 | tee "$out/gpqa.log"
  python3 "$out/gpqa-client.py" compare "$gpqa/triton/evalscope" "$out/gpqa-bf16" "$out/gpqa-comparison.json"
  echo "GDN BF16 GPQA comparison: $out/gpqa-comparison.json"
fi
