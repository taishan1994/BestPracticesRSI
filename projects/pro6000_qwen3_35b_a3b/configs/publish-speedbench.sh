#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

data="$PWD/benchmarks/speed-bench"
staged="$data/test-split-only/qualitative.jsonl"
prep_pid=1222427
bench_pid=1225349

# Publish only after the alternative stops writing and passes all dataset checks.
while docker inspect --format '{{.State.Running}}' qwen-speedbench-prepare-test-only 2>/dev/null |
  grep -qx true; do
  if [[ -s "$data/qualitative.sha256" ]]; then
    echo "The standard preparation finished first."
    exit 0
  fi
  sleep 20
done
if [[ -s "$data/qualitative.sha256" ]]; then
  echo "The standard preparation finished first."
  exit 0
fi
python3 - "$staged" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path
path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
ids = {row["question_id"] for row in rows}
categories = Counter(row["category"] for row in rows)
if len(rows) != 880 or len(ids) != 880 or len(categories) != 11 or set(categories.values()) != {80}:
    raise SystemExit(f"Qualitative split is incomplete: {len(rows)} rows and {categories}")
for row in rows:
    messages = row["messages"]
    if not messages or any(
        msg["role"] != "user" or not msg["content"].strip()
        or "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE" in msg["content"]
        for msg in messages
    ):
        raise SystemExit(f"Invalid messages at question {row['question_id']}")
print("Verified 880 unique questions, 11 categories of 80, and no unresolved placeholders")
PY

if ps -p "$prep_pid" -o args= | grep -Fxq 'bash benchmarks/speed-bench/prepare-official.sh'; then
  # Identify the standard preparation container by its exact mount and command.
  container=$(
    docker ps --filter ancestor=python:3.12-slim -q |
    xargs -r docker inspect |
    python3 -c 'import json,sys
data = sys.argv[1]
matches = [item["Id"] for item in json.load(sys.stdin)
           if any(m["Source"] == data and m["Destination"] == "/work" for m in item["Mounts"])
           and any("python /work/prepare.py --format raw --config qualitative" in part
                   for part in item["Config"]["Cmd"])]
if len(matches) != 1:
    raise SystemExit("Could not uniquely identify the original preparation container")
print(matches[0])' "$data"
  )
  docker stop --time 20 "$container"
fi
if [[ ! -s "$data/qualitative.sha256" ]]; then
  cp "$staged" "$data/qualitative.jsonl.next"
  mv "$data/qualitative.jsonl.next" "$data/qualitative.jsonl"
  (cd "$data" && sha256sum qualitative.jsonl >qualitative.sha256.next &&
    mv qualitative.sha256.next qualitative.sha256)
  echo "Published test-source-only reconstruction"
fi
if ! ps -p "$bench_pid" -o args= | grep -Fq 'bash configs/run-speedbench-mtp3.sh'; then
  # The old waiter may exit while the alternative publishes. Use its normal entry point.
  exec bash configs/run-speedbench-mtp3.sh 0
fi