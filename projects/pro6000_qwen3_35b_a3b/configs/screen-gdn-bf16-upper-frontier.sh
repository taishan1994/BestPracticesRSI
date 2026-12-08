#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 1 ]]; then
  set -- "$1" 1017 66 70 72 74
fi
if [[ $# -lt 3 || ! "$1" =~ ^mean-sla-gdn-bf16-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: $0 REFERENCE_RUN [SEED DECODE_CONCURRENCY...]" >&2
  exit 2
fi
reference="$PWD/runs/$1"
seed=$2
shift 2
for concurrency in "$@"; do
  [[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid concurrency: $concurrency" >&2; exit 2; }
done
control=qwen4-pro6000-gpu0
parent=qwen4-pro6000-gpu0-moe-triton-gdn-bf16
candidate=$parent
mixed_cap=${QWEN_BF16_MIXED_CAP:-}
if [[ -n "$mixed_cap" ]]; then
  [[ "$mixed_cap" =~ ^[1-9][0-9]*$ && "$mixed_cap" -lt 16384 && $# == 1 ]]
fi
out=$(mktemp -d "$PWD/runs/gdn-bf16-upper-frontier-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
if [[ -n "$mixed_cap" ]]; then
  candidate="$parent-mixed-cap$mixed_cap-${out##*-}"
fi
echo "BF16 upper frontier: $out"
exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
test "$(docker inspect --format '{{.State.Running}}' "$parent")" = false
docker inspect "$parent" >"$out/parent-container.json"
python3 - "$reference" "$out/parent-container.json" <<'PY'
import json, sys
from pathlib import Path
reference, current = map(Path, sys.argv[1:])
summary = json.loads((reference / "verification.json").read_text())
expected = json.loads((reference / "initial-containers.json").read_text())[1]
actual, = json.loads(current.read_text())
if (summary["completed_pairs"] != 3
        or not any(s["concurrency"] == 66 and s["eligible_candidate_pairs"] == 3 for s in summary["scenarios"])
        or any(expected[key] != actual[key] for key in ("Id", "Image", "Config", "Mounts"))
        or actual["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]):
    raise SystemExit("Expected the verified BF16 candidate on GPU 0")
PY
if [[ -n "$mixed_cap" ]]; then
  target=/usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py
  docker cp "$parent:$target" "$out/scheduler-original.py"
  python3 - "$out" "$mixed_cap" "$candidate" "$target" <<'PY'
import shlex
import sys
from pathlib import Path

out = Path(sys.argv[1])
cap, name, target = sys.argv[2:]
original = (out / "scheduler-original.py").read_text()
site = "        input_budget = self.scheduler_config.max_num_batched_tokens\n"
if original.count(site) != 1 or "throttle_prefills and not self.prefill_capacity_bound" not in original:
    raise SystemExit("Unexpected scheduler source in the pinned image")
candidate = original.replace(site, site + f"""        if (
            self.scheduler_config.enable_chunked_prefill
            and any(not request.is_prefill_chunk for request in self.running)
            and (self.waiting or any(request.is_prefill_chunk for request in self.running))
        ):
            input_budget = min(input_budget, {int(cap)})
            token_budget = min(token_budget, input_budget)
""")
compile(candidate, target, "exec")
(out / "scheduler.py").write_text(candidate)
bind = shlex.quote(f"{out / 'scheduler.py'}:{target}:ro")
launcher = Path("configs/serve-qwen4-gpu0.sh").read_text()
launcher = launcher.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={name}\n")
launcher = launcher.replace('-v "$MODEL:/model:ro"', f'-v "$MODEL:/model:ro" -v {bind}')
launcher = launcher.replace("--max-model-len auto ", "--max-model-len auto --max-num-batched-tokens 16384 --moe-backend triton --mamba-ssm-cache-dtype bfloat16 ")
launcher = launcher.replace("exec docker run -d", "exec docker create")
(out / "serve.sh").write_text(launcher)
PY
  bash -n "$out/serve.sh"
  sha256sum "$out/"{scheduler-original.py,scheduler.py,serve.sh} >"$out/scheduler.sha256"
  if docker inspect "$candidate" >/dev/null 2>&1; then
    echo "Scheduler candidate already exists: $candidate" >&2
    exit 1
  fi
else
  cp "$out/parent-container.json" "$out/container.json"
fi
cp "$0" "$out/runner.sh"
grep -E '  benchmarks/(mean-sla-frontier|compare-mean-sla-frontiers)\.py$' "$reference/runner.sha256" | sha256sum -c -
sha256sum "$out/runner.sh" "$reference/verification.json" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py >"$out/runner.sha256"
restore() {
  local result=$?
  trap - EXIT
  if [[ -n "${telemetry:-}" ]]; then
    kill "$telemetry" 2>/dev/null || true
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate" 2>/dev/null)" == true ]]; then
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
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
if [[ -n "$mixed_cap" ]]; then
  QWEN_IMAGE=$(docker inspect --format '{{.Image}}' "$parent") bash "$out/serve.sh" >"$out/container-id"
  docker inspect "$candidate" >"$out/container.json"
  python3 - "$out" "$target" <<'PY'
import json
import sys
from pathlib import Path

out, target = Path(sys.argv[1]), sys.argv[2]
parent, candidate = [json.loads((out / name).read_text())[0]
                     for name in ("parent-container.json", "container.json")]
mounts = [mount for mount in candidate["Mounts"] if mount["Destination"] != target]
patch, = [mount for mount in candidate["Mounts"] if mount["Destination"] == target]
host = dict(candidate["HostConfig"])
parent_host = dict(parent["HostConfig"])
host["Binds"] = [bind for bind in host["Binds"] if bind != f"{out / 'scheduler.py'}:{target}:ro"]
for config in (parent_host, host):
    # Docker create serializes the default differently from docker run.
    if config.get("OomKillDisable") is None:
        config["OomKillDisable"] = False
if (parent["Image"] != candidate["Image"] or parent["Mounts"] != mounts
        or parent_host != host or patch["RW"] or patch["Source"] != str(out / "scheduler.py")
        or any(parent["Config"][key] != candidate["Config"][key] for key in ("Cmd", "Entrypoint"))
        or sorted(parent["Config"]["Env"]) != sorted(candidate["Config"]["Env"])):
    raise SystemExit("The scheduler bind is not the only serving change")
PY
fi
docker start "$candidate" >"$out/candidate-start.log"
deadline=$((SECONDS+2400))
until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = true
  (( SECONDS < deadline )) || { echo "BF16 candidate failed readiness" >&2; exit 1; }
  sleep 10
done
mkdir "$out/smoke" "$out/frontier"
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry=$!
python3 -u - "$out/frontier" "$seed" "$@" <<'PY' | tee "$out/frontier.log"
import importlib.util
import json
import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("frontier", "benchmarks/mean-sla-frontier.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.SEED = int(sys.argv[2])
levels = list(map(int, sys.argv[3:]))
validation = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
rows = []
for output, concurrency in [(1, 8), *((1024, level) for level in levels)]:
    row = bench.measure(folder, output, concurrency)
    _, metric, limit = validation["SCENARIOS"][output]
    validation["validate_point"](folder / f"o{output}-c{concurrency}.json", row, output, metric, limit)
    rows.append({"output_tokens": output, **row})
    next_path = folder / "summary.json.next"
    next_path.write_text(json.dumps({"seed": bench.SEED, "completed": len(rows), "points": rows}, indent=2, allow_nan=False) + "\n")
    next_path.replace(folder / "summary.json")
PY
