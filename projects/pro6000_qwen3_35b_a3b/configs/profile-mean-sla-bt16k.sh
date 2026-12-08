#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 ]]
run="$PWD/runs/$1"
control=qwen4-pro6000-gpu0
if [[ "$1" =~ ^mean-sla-bt16k-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]; then
  mode=bt16k
  reference="$run/seed-1003/candidate/container.json"
elif [[ "$1" =~ ^mean-sla-moe-triton-limit-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]; then
  mode=moe-triton
  reference="$run/container.json"
elif [[ "$1" =~ ^gdn-bf16-upper-frontier-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]; then
  mode=gdn-bf16
  reference="$run/container.json"
else
  echo "Expected a completed Qwen4 verification run" >&2
  exit 2
fi
profiled="qwen4-pro6000-gpu0-$mode-profile"
out=$(mktemp -d "$PWD/runs/mean-sla-$mode-profile-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Fixed-length profiling evidence: %s\n' "$out"

exec 9>runs/gpu0-baseline.lock
flock -w 7200 9
test -s "$reference"
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
args=()
if [[ "$mode" == moe-triton ]]; then
  concurrency=$(python3 - "$run/limit-summary.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
if len(result["runs"]) != 3:
    raise SystemExit("Expected three completed decode repeats")
point = result["selected"]
print(point["concurrency"] if point else 47)
PY
)
  args=(--decode-concurrency "$concurrency")
elif [[ "$mode" == gdn-bf16 ]]; then
  concurrency=$(python3 - "$run" <<'PY'
import json
import runpy
import sys
from pathlib import Path

run = Path(sys.argv[1])
summary = json.loads((run / "frontier/summary.json").read_text())
if summary["completed"] != 2 or [p["output_tokens"] for p in summary["points"]] != [1, 1024]:
    raise SystemExit("Expected a completed paired diagnostic reference")
validator = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
for point in summary["points"]:
    row = dict(point)
    output = row.pop("output_tokens")
    _, metric, limit = validator["SCENARIOS"][output]
    validator["validate_point"](run / "frontier" / f"o{output}-c{row['concurrency']}.json", row, output, metric, limit)
print(summary["points"][1]["concurrency"])
PY
)
  args=(--decode-concurrency "$concurrency" --paired)
fi
if docker inspect "$profiled" >/dev/null 2>&1; then
  echo "Profiler service container already exists" >&2
  exit 1
fi
export QWEN_IMAGE
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' "$control")
grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
mkdir "$out/traces" "$out/smoke"
python3 - "$out" "$profiled" "$mode" <<'PY'
import json
import shlex
import sys
from pathlib import Path

out = Path(sys.argv[1])
name = sys.argv[2]
config = {
    "profiler": "torch",
    "torch_profiler_dir": "/traces",
    "torch_profiler_with_stack": False,
    "torch_profiler_activities": ["CPU", "CUDA"],
    "detailed_trace_annotation": True,
    "ignore_frontend": True,
}
args = ["--max-num-batched-tokens", "16384",
        "--profiler-config", json.dumps(config, separators=(",", ":"))]
if sys.argv[3] in ("moe-triton", "gdn-bf16"):
    args += ["--moe-backend", "triton"]
if sys.argv[3] == "gdn-bf16":
    args += ["--mamba-ssm-cache-dtype", "bfloat16"]
mount = shlex.quote(f"{out / 'traces'}:/traces")
text = Path("configs/serve-qwen4-gpu0.sh").read_text()
text = text.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={name}\n")
text = text.replace('-v "$MODEL:/model:ro"', f'-v "$MODEL:/model:ro" -v {mount}')
text = text.replace("--max-model-len auto ", f"--max-model-len auto {shlex.join(args)} ")
(out / "serve.sh").write_text(text)
PY
bash -n "$out/serve.sh"
cp "$0" "$out/runner.sh"
cp benchmarks/profile-mean-sla.py "$out/client.py"
sha256sum "$out/runner.sh" "$out/client.py" configs/serve-qwen4-gpu0.sh benchmarks/mean-sla-frontier.py >"$out/protocol.sha256"

restore() {
  local result=$?
  trap - EXIT
  if [[ -s "$out/container-id" ]]; then
    if [[ "$(docker inspect --format '{{.State.Running}}' "$profiled")" == true ]]; then
      docker stop --timeout 30 "$profiled" >>"$out/restore.log" 2>&1 || result=1
    fi
    docker logs --timestamps "$profiled" >"$out/server.log" 2>&1 || true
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
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
bash "$out/serve.sh" >"$out/container-id"
docker inspect "$profiled" >"$out/container.json"
python3 - "$reference" "$out/container.json" <<'PY'
import json
import sys
from pathlib import Path

a, b = [json.loads(Path(path).read_text())[0] for path in sys.argv[1:]]
cmd = list(b["Config"]["Cmd"])
i = cmd.index("--profiler-config")
del cmd[i:i + 2]
if cmd != a["Config"]["Cmd"] or a["Image"] != b["Image"]:
    raise SystemExit("Profiler serving configuration changed outside instrumentation")
if a["HostConfig"]["DeviceRequests"] != b["HostConfig"]["DeviceRequests"]:
    raise SystemExit("Profiler GPU assignment changed")
PY
deadline=$((SECONDS+2400))
until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  test "$(docker inspect --format '{{.State.Running}}' "$profiled")" = true
  (( SECONDS < deadline )) || { echo "Profile service failed readiness" >&2; exit 1; }
  sleep 10
done
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
python3 -u benchmarks/profile-mean-sla.py "$out/diagnostic" "${args[@]}" 2>&1 | tee "$out/workload.log"
find "$out/traces" -type f -printf '%f %s bytes\n' | tee "$out/trace-index.txt"
test -s "$out/trace-index.txt"
