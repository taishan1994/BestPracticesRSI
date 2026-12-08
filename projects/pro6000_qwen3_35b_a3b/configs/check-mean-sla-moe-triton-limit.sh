#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && "$1" =~ ^mean-sla-moe-triton-upper-frontier-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
screen="$PWD/runs/$1"
control=qwen4-pro6000-gpu0
candidate=qwen4-pro6000-gpu0-moe-triton
out=$(mktemp -d "$PWD/runs/mean-sla-moe-triton-limit-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Triton MoE limit verification evidence: %s\n' "$out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
test "$(docker inspect --format '{{.State.Running}}' "$candidate")" = false
docker inspect "$candidate" >"$out/container.json"
sed -n '2,3p' "$screen/runner.sha256" | sha256sum -c -
sha256sum "$0" benchmarks/mean-sla-frontier.py benchmarks/compare-mean-sla-frontiers.py >"$out/runner.sha256"
selection=$(python3 - "$screen" "$out/container.json" <<'PY'
import json
import runpy
import sys
from pathlib import Path

screen, current_path = map(Path, sys.argv[1:])
previous = json.loads((screen / "container.json").read_text())[0]
current = json.loads(current_path.read_text())[0]
if any(previous[key] != current[key] for key in ("Id", "Image", "Config", "Mounts")):
    raise SystemExit("Triton container differs from the upper-frontier experiment")
folder = screen / "frontier"
summary = json.loads((folder / "summary.json").read_text())
validate = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["validate_point"]
for row in summary["candidate_points"]:
    validate(folder / f'o1024-c{row["concurrency"]}.json', row, 1024, "mean_tpot_ms", 30)
eligible = [row for row in summary["candidate_points"] if row["eligible"]]
best = max(eligible, key=lambda row: row["output_tok_s"])
if best != summary["candidate_best"] or not any(row["concurrency"] == 64 for row in eligible):
    raise SystemExit("The screen must contain the verified best point and an eligible C64")
print(*sorted({64, best["concurrency"], max(row["concurrency"] for row in eligible)}))
PY
)
read -r -a points <<<"$selection"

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
for seed in 1008 1009 1010; do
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
  python3 quality/smoke_api.py "$dir/smoke" 2>&1 | tee "$dir/smoke.log"
  printf 'Triton MoE limit verification, seed %s, points %s\n' "$seed" "$selection"
  python3 -u - "$dir/points" "$seed" "${points[@]}" <<'PY' | tee "$dir/bench.log"
import importlib.util
import json
import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[1])
seed, *points = map(int, sys.argv[2:])
if seed % 2:
    points.reverse()
spec = importlib.util.spec_from_file_location("mean_sla_frontier", "benchmarks/mean-sla-frontier.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
benchmark.SEED = seed
validate = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")["validate_point"]
rows = {}
for concurrency in points:
    row = benchmark.measure(folder, 1024, concurrency)
    validate(folder / f"o1024-c{concurrency}.json", row, 1024, "mean_tpot_ms", 30)
    rows[concurrency] = row
(folder / "checked.json").write_text(json.dumps({"seed": seed, "points": rows}, indent=2) + "\n")
PY
done
python3 - "$out" "${points[@]}" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
runs = [json.loads((root / f"seed-{seed}/points/checked.json").read_text()) for seed in (1008, 1009, 1010)]
summary = []
for concurrency in sys.argv[2:]:
    rows = [run["points"][concurrency] for run in runs]
    point = {
        "concurrency": int(concurrency),
        "eligible": sum(row["eligible"] for row in rows),
        "mean_output_tok_s": mean(row["output_tok_s"] for row in rows),
        "mean_tpot_ms": mean(row["mean_tpot_ms"] for row in rows),
        "max_run_mean_tpot_ms": max(row["mean_tpot_ms"] for row in rows),
    }
    summary.append(point)
    print(f'C{concurrency}: {point["eligible"]}/{len(rows)} seeds met mean TPOT <= 30 ms')
best = max((point for point in summary if point["eligible"] == len(runs)),
           key=lambda point: point["mean_output_tok_s"], default=None)
result = {"runs": runs, "points": summary, "selected": best}
(root / "limit-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
PY
