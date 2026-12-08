#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 || ! "$2" =~ ^gdn-bf16-upper-frontier-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]; then
  echo "Usage: $0 REFERENCE_RUN SCREEN_RUN" >&2
  exit 2
fi
reference=$1
screen="$PWD/runs/$2/frontier"
out=$(mktemp -d "$PWD/runs/gdn-bf16-upper-verification-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "BF16 upper verification: $out"

# Wait for the screen to release GPU 0 and restore the baseline.
flock -w 10800 runs/gpu0-baseline.lock true
levels=$(python3 - "$screen" <<'PY'
import json
import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[1])
screen = json.loads((folder / "summary.json").read_text())
points = screen["points"]
expected = [(1, 8), (1024, 66), (1024, 70), (1024, 72), (1024, 74)]
if screen["seed"] != 1017 or screen["completed"] != len(expected):
    raise SystemExit("Incomplete seed 1017 screen")
if [(point["output_tokens"], point["concurrency"]) for point in points] != expected:
    raise SystemExit("Unexpected screen points")

validator = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
for point in points:
    row = dict(point)
    output = row.pop("output_tokens")
    _, latency, limit = validator["SCENARIOS"][output]
    validator["validate_point"](folder / f"o{output}-c{row['concurrency']}.json", row, output, latency, limit)

eligible = [point for point in points[2:] if point["eligible"]]
if eligible:
    best = max(eligible, key=lambda point: point["output_tok_s"])
    print(*sorted({66, best["concurrency"], max(point["concurrency"] for point in eligible)}))
PY
)
if [[ -z "$levels" ]]; then
  echo "No higher concurrency passed the screen"
  exit 0
fi
read -r -a selected <<<"$levels"
echo "Repeating Decode concurrency: ${selected[*]}"
cp "$screen/summary.json" "$out/screen.json"
cp "$0" "$out/runner.sh"

for seed in 1018 1019 1020; do
  order=("${selected[@]}")
  if [[ "$seed" == 1019 ]]; then
    mapfile -t order < <(printf '%s\n' "${selected[@]}" | sort -nr)
  fi
  bash configs/screen-gdn-bf16-upper-frontier.sh "$reference" "$seed" "${order[@]}" | tee "$out/seed-$seed.log"
  run=$(sed -n 's/^BF16 upper frontier: //p' "$out/seed-$seed.log")
  test -s "$run/frontier/summary.json"
  cp "$run/frontier/summary.json" "$out/seed-$seed.json"
  printf '%s\t%s\n' "$seed" "$run" >>"$out/run-index.tsv"
done
