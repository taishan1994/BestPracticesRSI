#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-bt16k-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
verification="$PWD/runs/$1"
control=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-bt16k
out=$(mktemp -d "$PWD/runs/mean-sla-bt16k-limit-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Batch-token limit evidence: %s\n' "$out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = false
docker inspect "$control" "$candidate" >"$out/container-identities.json"
python3 - "$verification" "$out/container-identities.json" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
verification = json.loads((root / "verification.json").read_text())
if verification["completed_pairs"] != 3:
    raise SystemExit("Missing the three shared-concurrency pairs")
previous = json.loads((root / "initial-containers.json").read_text())
current = json.loads(Path(sys.argv[2]).read_text())
for original, live in zip(previous, current):
    if any(original[key] != live[key] for key in ("Id", "Image", "Config")):
        raise SystemExit("Verification container identity changed")
frontier = json.loads((root / "frontier-comparison.json").read_text())
if frontier["scenarios"][1]["candidate_best"]["concurrency"] != 58:
    raise SystemExit("Expected C58 as the limit to verify")
PY
sha256sum "$0" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py >"$out/runner.sha256"

stop_if_running() {
  if [[ "$(docker inspect --format '{{.State.Running}}' "$1")" == true ]]; then
    docker stop --timeout 30 "$1"
  fi
}

restore() {
  local result=$?
  trap - EXIT
  stop_if_running "$candidate" >>"$out/restore.log" 2>&1 || result=1
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control")" != true ]]; then
    docker start "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}
trap restore EXIT
stop_if_running "$control" >"$out/control-stop.log"
for seed in 1005 1006 1007; do
  dir="$out/seed-$seed"
  mkdir -p "$dir/smoke" "$dir/points"
  stop_if_running "$candidate" >>"$dir/switch.log"
  idle_deadline=$((SECONDS+90))
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < idle_deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
    sleep 3
  done
  docker start "$candidate" >>"$dir/switch.log"
  deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = true
    (( SECONDS < deadline )) || { echo "Candidate failed to become ready" >&2; exit 1; }
    sleep 10
  done
  docker inspect "$candidate" >"$dir/container.json"
  python3 quality/smoke_api.py "$dir/smoke" 2>&1 | tee "$dir/smoke.log"
  printf 'Limit verification at C58, seed %s\n' "$seed"
  python3 -u - "$dir/points" "$seed" <<'PY' | tee "$dir/bench.log"
import importlib.util
import json
import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[1])
seed = int(sys.argv[2])
spec = importlib.util.spec_from_file_location("mean_sla_frontier", "benchmarks/mean-sla-frontier.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
benchmark.SEED = seed
row = benchmark.measure(folder, 1024, 58)
validate = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["validate_point"]
validate(folder / "o1024-c58.json", row, 1024, "mean_tpot_ms", 30)
(folder / "checked.json").write_text(json.dumps({"seed": seed, "metrics": row}, indent=2) + "\n")
PY
done
python3 - "$out" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads((root / f"seed-{seed}/points/checked.json").read_text()) for seed in (1005, 1006, 1007)]
result = {"concurrency": 58, "runs": rows,
          "eligible": sum(row["metrics"]["eligible"] for row in rows)}
(root / "limit-summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(f'C58: {result["eligible"]}/{len(rows)} seeds met mean TPOT <= 30 ms')
PY
