#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

tag=registry-1.docker.io/vllm/vllm-openai:qwen4
name=qwen4-pro6000-gpu0
pull_pid="$1"
mkdir -p runs
exec 9>runs/gpu0-baseline.lock
flock -n 9
out=$(mktemp -d "runs/deployment-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Evidence: $out"

until docker image inspect "$tag" >/dev/null 2>&1; do
  if ! ps -p "$pull_pid" -o args= | grep -Fxq "docker pull $tag"; then
    # The tag can appear between the first inspection and the process check.
    docker image inspect "$tag" >/dev/null 2>&1 && break
    echo "Pull ended without a local tag" >&2
    exit 1
  fi
  sleep 30
done

digest=$(docker image inspect "$tag" --format '{{range .RepoDigests}}{{println .}}{{end}}' |
  awk -F@ '$1 ~ /(^|\/)vllm\/vllm-openai$/ && $2 ~ /^sha256:/ {print $0; exit}')
if [[ ! "$digest" =~ @sha256:[0-9a-f]{64}$ ]]; then
  echo "Missing official repository digest" >&2
  exit 1
fi
export QWEN_IMAGE="$digest"
docker image inspect "$QWEN_IMAGE" >"$out/image.json"
sha256sum task.yaml configs/serve-qwen4-gpu0.sh configs/run-baseline-matrix.sh \
  benchmarks/workload-matrix.md quality/smoke-spec.md quality/smoke_api.py \
  >"$out/protocol.sha256"

bash configs/serve-qwen4-gpu0.sh >"$out/container-id"
docker inspect "$name" >"$out/container.json"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv -l 5 >"$out/gpu0.csv" &
telemetry_pid=$!
cleanup() {
  kill "$telemetry_pid" 2>/dev/null || true
  docker logs --timestamps "$name" >"$out/server.log" 2>&1 || true
}
trap cleanup EXIT
deadline=$((SECONDS + 2400))
until curl --max-time 5 -fsS http://127.0.0.1:18000/v1/models >/dev/null 2>&1; do
  if [[ "$(docker inspect --format '{{.State.Running}}' "$name")" != true ]] ||
     (( SECONDS >= deadline )); then
    echo "Service exited or readiness timed out; see $out/server.log" >&2
    exit 1
  fi
  sleep 15
done

mkdir "$out/smoke"
python3 quality/smoke_api.py "$out/smoke" 2>&1 | tee "$out/smoke.log"
bash configs/run-baseline-matrix.sh 2>&1 | tee "$out/baseline.log"
echo "Baseline matrix runner finished"