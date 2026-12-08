#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ( $# == 2 || $# == 3 ) && "$1" =~ ^mean-sla-moe-triton-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ &&
  "$2" =~ ^mean-sla-mtp3-bt16k-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
verification="$PWD/runs/$1"
baseline="$PWD/runs/$2"
control=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-moe-triton
prior=
stage=frontier
if [[ $# == 3 ]]; then
  [[ "$3" =~ ^mean-sla-moe-triton-frontier-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
  prior="$PWD/runs/$3"
  stage=upper-frontier
fi
out=$(mktemp -d "$PWD/runs/mean-sla-moe-triton-$stage-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Triton MoE decode frontier evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 7200 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = false
docker inspect "$candidate" >"$out/container.json"
python3 - "$verification" "$baseline" "$out/container.json" "$prior" <<'PY'
import json
import sys
from pathlib import Path

verification, baseline, candidate = map(Path, sys.argv[1:4])
paired = json.loads((verification / "verification.json").read_text())
if paired["completed_pairs"] != 3 or paired["scenarios"][1]["eligible_candidate_pairs"] != 3:
    raise SystemExit("Expected three eligible Triton decode verification pairs")
if paired["scenarios"][1]["min_throughput_change_pct"] <= 0:
    raise SystemExit("Expected a consistent decode throughput improvement")
expected = json.loads((verification / "initial-containers.json").read_text())
actual = [json.loads((baseline / "container.json").read_text())[0],
          json.loads(candidate.read_text())[0]]
for a, b in zip(expected, actual):
    if any(a[key] != b[key] for key in ("Id", "Image", "Config")):
        raise SystemExit("The control or candidate differs from the verified one")
if sys.argv[4]:
    prior = Path(sys.argv[4])
    old = json.loads((prior / "container.json").read_text())[0]
    if any(old[key] != actual[1][key] for key in ("Id", "Image", "Config")):
        raise SystemExit("The upper-frontier test needs the previous candidate container")
    summary = json.loads((prior / "frontier/summary.json").read_text())
    points = [row for row in summary["candidate_points"] if row["concurrency"] == 64]
    if len(points) != 1 or not points[0]["eligible"]:
        raise SystemExit("Expected a validated, eligible C64 starting point")
PY
head -1 "$baseline/runner.sha256" | sha256sum -c -
sha256sum "$0" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py >"$out/runner.sha256"

restore() {
  local result=$?
  trap - EXIT
  if [[ -n "${telemetry:-}" ]]; then
    kill "$telemetry" 2>/dev/null || true
  fi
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
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
docker start "$candidate" >"$out/candidate-start.log"
deadline=$((SECONDS+2400))
until curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = true
  (( SECONDS < deadline )) || { echo "Triton candidate failed readiness" >&2; exit 1; }
  sleep 10
done
mkdir "$out/smoke" "$out/frontier"
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry=$!
python3 -u - "$out" "$baseline" "$prior" <<'PY' | tee "$out/frontier.log"
import json
import runpy
import sys
from pathlib import Path

root, baseline = map(Path, sys.argv[1:3])
folder = root / "frontier"
runner = runpy.run_path("benchmarks/mean-sla-frontier.py")
comparison = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
def run_cell(concurrency):
    row = runner["measure"](folder, 1024, concurrency)
    if not row["valid"]:
        raise RuntimeError(f"Invalid decode cell C{concurrency}")
    return row

if sys.argv[3]:
    tested = [run_cell(64)]
    low, high = 64, 64
    if tested[0]["eligible"]:
        for concurrency in (72, 80):
            row = run_cell(concurrency)
            tested.append(row)
            high = concurrency
            if not row["eligible"]:
                break
            low = concurrency
        while high - low > 1:
            mid = (low + high) // 2
            row = run_cell(mid)
            tested.append(row)
            if row["eligible"]:
                low = mid
            else:
                high = mid
    candidate = {"output_tokens": 1024, "tested": tested}
else:
    candidate = runner["search"](folder, 1024, 64)
    if not any(row["concurrency"] == 58 for row in candidate["tested"]):
        candidate["tested"].append(run_cell(58))
candidate["tested"].sort(key=lambda entry: entry["concurrency"])
candidate["selected"] = max((entry for entry in candidate["tested"] if entry["eligible"]),
                            key=lambda entry: entry["output_tok_s"], default=None)
control = json.loads((baseline / "frontier/summary.json").read_text())[1]
old_points, old_best = comparison["select_scene"](baseline, control)
new_points, new_best = comparison["select_scene"](root, candidate)
direct = comparison["matched_points"](old_points, new_points, "output_tok_s", "mean_tpot_ms")
result = {"status": "screening_observation", "input_tokens": 8192, "output_tokens": 1024,
          "seed": runner["SEED"], "highest_concurrency_tested": max(new_points),
          "control_best": old_best, "candidate_best": new_best,
          "candidate_points": list(new_points.values()), "matched_concurrency": direct}
(folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"Triton decode frontier: {folder / 'summary.json'}")
PY
