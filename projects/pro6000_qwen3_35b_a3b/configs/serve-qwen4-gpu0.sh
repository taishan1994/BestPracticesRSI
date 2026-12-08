#!/usr/bin/env bash
set -euo pipefail

IMAGE=${QWEN_IMAGE:-registry-1.docker.io/vllm/vllm-openai:qwen4}
MODEL=/home/gob001915/pro6000_qwen3_35b_a3b/models/Qwen4-35B-A3B-FP8
NAME=qwen4-pro6000-gpu0
PORT=18000

if [[ ! -f "$MODEL/model.safetensors.index.json" ]]; then
  echo "Model index missing: $MODEL/model.safetensors.index.json" >&2
  exit 2
fi
expected=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(set(d["weight_map"].values())))' "$MODEL/model.safetensors.index.json")
actual=$(find -L "$MODEL" -maxdepth 1 -type f -name 'model-*.safetensors' | wc -l)
if [[ "$actual" -ne "$expected" ]]; then
  echo "Model shards incomplete: found $actual, expected $expected" >&2
  exit 2
fi
if find -L "$MODEL" -maxdepth 1 -type f -name 'model-*.safetensors' -size 0 | grep -q .; then
  echo "Found empty model shard" >&2
  exit 2
fi
docker image inspect "$IMAGE" >/dev/null
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Container $NAME already exists; inspect/remove it explicitly before rerunning." >&2
  exit 3
fi
IFS=, read -r free_mb util <<<"$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if [[ ! "$free_mb" =~ ^[0-9]+$ || ! "$util" =~ ^[0-9]+$ ]] || (( free_mb < 90000 || util > 5 )); then
  echo "GPU 0 is not idle enough: free=${free_mb}MiB util=${util}%" >&2
  exit 4
fi

exec docker run -d --name "$NAME" --label codex.experiment=pro6000_qwen4_35b_a3b \
  --gpus '"device=0"' --privileged --ipc=host \
  -p "127.0.0.1:${PORT}:${PORT}" \
  -v "$MODEL:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  "$IMAGE" /model \
  --host 0.0.0.0 --port "$PORT" \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len auto --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
