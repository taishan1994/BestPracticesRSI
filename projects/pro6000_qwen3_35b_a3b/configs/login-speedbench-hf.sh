#!/usr/bin/env bash
# Run interactively on the benchmark node. Token entry stays in the Hugging Face CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
deps="$PWD/benchmarks/speed-bench/deps"
test -d "$deps/huggingface_hub"
umask 077
hf_dir="$HOME/.cache/huggingface"
mkdir -p "$hf_dir"
exec docker run --rm -it --user "$(id -u):$(id -g)" \
  -e HF_HOME=/hf -e PYTHONPATH=/deps \
  -v "$hf_dir:/hf" -v "$deps:/deps:ro" \
  python:3.12-slim python -m huggingface_hub.cli.hf auth login --no-add-to-git-credential