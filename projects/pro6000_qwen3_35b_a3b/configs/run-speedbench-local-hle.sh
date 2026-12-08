#!/usr/bin/env bash
set -euo pipefail
cd /home/gob001915/pro6000_qwen3_35b_a3b
test -s benchmarks/speed-bench/hle-http/verified.json
if [[ -s benchmarks/speed-bench/qualitative.sha256 ]]; then
  echo "Complete split already published"
  exit 0
fi
if docker inspect --format '{{.State.Running}}' qwen-speedbench-prepare-authorized 2>/dev/null | grep -qx true; then
  docker inspect --format '{{json .Config.Cmd}}' qwen-speedbench-prepare-authorized |
    grep -Fq '/work/prepare-test-split.py'
  docker stop --timeout 15 qwen-speedbench-prepare-authorized
fi
d="$PWD/benchmarks/speed-bench"
docker run --rm --name qwen-speedbench-prepare-local-hle --user "$(id -u):$(id -g)" \
  -e HOME=/work -e PYTHONPATH=/work/deps -v "$d:/work" -w /work \
  python:3.12-slim python -u /work/prepare-verified-hle.py
exec bash configs/publish-speedbench.sh
