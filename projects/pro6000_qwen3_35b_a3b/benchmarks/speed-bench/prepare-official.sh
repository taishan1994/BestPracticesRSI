#!/usr/bin/env bash
set -euo pipefail
cd /home/gob001915/pro6000_qwen3_35b_a3b/benchmarks/speed-bench
curl -fsSL --retry 2 --max-time 60 \
  https://raw.githubusercontent.com/NVIDIA-NeMo/Gym/04108c253178cf348b2d939f6a8c5dc481626cfd/benchmarks/speed-bench/prepare.py \
  -o prepare.py
sha256sum prepare.py >prep.sha256
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work \
  -v "$PWD:/work" -w /work python:3.12-slim \
  sh -eu -c '
    python -m pip install --disable-pip-version-check --target /work/deps datasets tiktoken pandas numpy aiohttp
    PYTHONPATH=/work/deps python -m pip list --path /work/deps --format=freeze >/work/prep-versions.txt
    PYTHONPATH=/work/deps python /work/prepare.py --format raw --config qualitative \
      --dataset-revision fa4e669bee2a4393c56aa8ed05a7c667897f9590 --output-dir /work
  '
test "$(wc -l <qualitative.jsonl)" -eq 880
if grep -Fq 'FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH' qualitative.jsonl; then
  echo 'Official placeholder remained unresolved' >&2
  exit 1
fi
sha256sum qualitative.jsonl >qualitative.sha256
