#!/usr/bin/env bash
# Resume only after the node's user has authenticated and HLE access is verified.
set -euo pipefail
cd "$(dirname "$0")/.."
data="$PWD/benchmarks/speed-bench"
token="$HOME/.cache/huggingface/token"

has_access() {
  python3 - "$token" <<'PY'
import http.client
import sys
from pathlib import Path

path = (
    "/datasets/cais/hle/resolve/021a3d71f516a7ac28ceb8d284969902edf1edeb/"
    "data/test-00000-of-00001.parquet"
)
try:
    token = Path(sys.argv[1]).read_text().strip()
    if not token:
        raise SystemExit(1)
    conn = http.client.HTTPSConnection("huggingface.co", timeout=12)
    try:
        conn.request("HEAD", path, headers={"Authorization": f"Bearer {token}"})
        status = conn.getresponse().status
    finally:
        conn.close()
except (OSError, ValueError, http.client.HTTPException):
    raise SystemExit(1)
raise SystemExit(0 if status in (200, 302, 303, 307, 308) else 1)
PY
}

echo "Waiting for user-authorized HLE access on this node"
until [[ -s "$token" ]] && has_access; do
  [[ ! -s "$data/qualitative.sha256" ]] || exit 0
  sleep 60
done
echo "Verified authenticated access to the pinned HLE file"
while docker inspect --format '{{.State.Running}}' qwen-speedbench-prepare-test-only \
  2>/dev/null | grep -qx true; do
  sleep 20
done
[[ ! -s "$data/qualitative.sha256" ]] || exit 0
docker run --rm --name qwen-speedbench-prepare-authorized \
  --user "$(id -u):$(id -g)" -e HOME=/work -e PYTHONPATH=/work/deps \
  -e HF_TOKEN_PATH=/run/hf-token -v "$token:/run/hf-token:ro" \
  -v "$data:/work" -w /work python:3.12-slim python /work/prepare-test-split.py
exec bash configs/publish-speedbench.sh