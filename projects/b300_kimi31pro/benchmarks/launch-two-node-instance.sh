#!/usr/bin/env bash
# E02: one vLLM engine across two reserved, eight-GPU hosts.
set -euo pipefail

rank=${1:-}
case "$rank" in
  0|1) ;;
  *) echo "Usage: bash $0 {0|1}" >&2; exit 2 ;;
esac
: "${LEASE_ID:?Set the lease ID used to arm lease-cleanup.sh on both nodes}"
: "${IMAGE:?Set the verified local Docker image ID or repository digest}"
: "${HEAD_IP:?Set the experiment head node's private IPv4}"
: "${WORKER_IP:?Set the experiment worker node's private IPv4}"
: "${NCCL_SOCKET_IFNAME:?Set the validated node-local control network interface}"
: "${NCCL_IB_HCA:?Set the validated node-local RDMA HCA selection}"
: "${MODEL_DIR:?Set the verified local model path}"
: "${DRAFT_MODEL_DIR:?Set the verified local DSpark checkpoint path}"
: "${VLLM_API_KEY:?Set the shared experiment API key}"
[[ "$LEASE_ID" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]] || {
  echo "Invalid lease ID." >&2; exit 2;
}
[[ "$IMAGE" =~ (^sha256:|@sha256:)[0-9a-f]{64}$ ]] || {
  echo "IMAGE must be pinned by ID or digest." >&2; exit 2;
}
headless=()
bind=$HEAD_IP
if [[ "$rank" == 1 ]]; then
  bind=$WORKER_IP
  headless=(--headless)
fi
python3 - "$HEAD_IP" "$WORKER_IP" <<'PY'
from ipaddress import IPv4Network, IPv4Address
import sys

ranges = [IPv4Network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
addresses = [IPv4Address(value) for value in sys.argv[1:]]
if len(set(addresses)) != 2 or any(not any(ip in net for net in ranges) for ip in addresses):
    raise SystemExit("Two distinct RFC1918 IPv4 addresses are required.")
PY
ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$bind" >/dev/null
cutoff=${EXPERIMENT_DEADLINE:-2026-12-04T07:00:00+08:00}
(( $(date +%s) < $(date -d "$cutoff" +%s) - 900 )) || {
  echo "Not enough time remains in the GPU reservation." >&2; exit 2;
}
systemctl is-active --quiet "rsi-k31-cleanup-$LEASE_ID.timer" || {
  echo "Arm the experimental cleanup timer on this node first." >&2; exit 2;
}

model=$(realpath "$MODEL_DIR")
draft=$(realpath "$DRAFT_MODEL_DIR")
[[ -r "$model/config.json" && -r "$draft/config.json" ]] || {
  echo "Missing local model or draft config.json." >&2; exit 2;
}
usage=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if ! awk 'NF == 1 && $1 ~ /^[0-9]+$/ {count++; if ($1 >= 1024) used++} END {exit (count != 8 || used != 0)}' <<< "$usage"; then
  echo "All eight GPUs on this node must be free before launch." >&2
  exit 2
fi
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || {
  echo "Existing GPU compute processes detected." >&2; exit 2;
}
docker image inspect "$IMAGE" >/dev/null

case "${PARALLEL_LAYOUT:-tp16}" in
  tp16) parallel=(--tensor-parallel-size 16 --decode-context-parallel-size 8) ;;
  tp8pp2) parallel=(--tensor-parallel-size 8 --pipeline-parallel-size 2
                    --decode-context-parallel-size 8) ;;
  *) echo "PARALLEL_LAYOUT must be tp16 or tp8pp2." >&2; exit 2 ;;
esac
devices=()
for device in /dev/infiniband/*; do
  [[ ! -c "$device" ]] || devices+=(--device "$device")
done
(( ${#devices[@]} > 0 )) || { echo "No RDMA devices present." >&2; exit 2; }

export VLLM_API_KEY NCCL_SOCKET_IFNAME NCCL_IB_HCA
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_IB_DISABLE=0
export VLLM_HOST_IP=$bind
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_USE_NCCL_SYMM_MEM=0
export VLLM_ENABLE_GEMM_RS=0
export VLLM_KIMI_K3_GEMM_AR=0
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec docker run --pull never --rm --name "rsi-k31-$LEASE_ID-e02-$rank" \
  --label com.bestpracticesrsi.project=b300_kimi31pro \
  --label "com.bestpracticesrsi.lease=$LEASE_ID" \
  --network host --ipc host --gpus all --user 0:0 --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  "${devices[@]}" \
  --mount "type=bind,src=$model,dst=/model,readonly" \
  --mount "type=bind,src=$draft,dst=/draft,readonly" \
  -e VLLM_API_KEY -e VLLM_HOST_IP -e VLLM_ENGINE_READY_TIMEOUT_S \
  -e VLLM_USE_V2_MODEL_RUNNER -e VLLM_SSM_CONV_STATE_LAYOUT -e HF_HUB_OFFLINE -e TRANSFORMERS_OFFLINE \
  -e VLLM_USE_NCCL_SYMM_MEM -e VLLM_ENABLE_GEMM_RS \
  -e VLLM_KIMI_K3_GEMM_AR -e VLLM_ALLREDUCE_USE_FLASHINFER \
  -e NCCL_DEBUG -e NCCL_SOCKET_IFNAME -e GLOO_SOCKET_IFNAME \
  -e NCCL_IB_DISABLE -e NCCL_IB_HCA -e NCCL_IB_GID_INDEX -e NCCL_NVLS_ENABLE \
  --entrypoint vllm "$IMAGE" serve /model \
  --distributed-executor-backend mp --nnodes 2 --node-rank "$rank" \
  --master-addr "$HEAD_IP" --master-port 28201 "${headless[@]}" "${parallel[@]}" \
  --disable-custom-all-reduce \
  --host "$bind" --port 28180 --served-model-name moonshotai/Kimi-K3.1-Pro \
  --trust-remote-code --load-format "${LOAD_FORMAT:-fastsafetensors}" \
  --language-model-only --kv-cache-dtype fp8 --max-model-len 1048576 \
  --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1 \
  --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
  --mamba-cache-dtype float32 --mamba-ssm-cache-dtype float32 \
  --enable-prefix-caching --enable-chunked-prefill --no-enable-flashinfer-autotune \
  --max-num-seqs "${MAX_NUM_SEQS:-64}" --max-num-batched-tokens "${MAX_BATCH_TOKENS:-16384}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --stream-interval 1 --override-generation-config '{"temperature":1.0,"top_p":0.95}' \
  --reasoning-parser kimi_k3 --enable-auto-tool-choice --tool-call-parser kimi_k3 \
  --speculative-config '{"model":"/draft","method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
