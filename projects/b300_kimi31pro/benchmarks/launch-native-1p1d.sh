#!/usr/bin/env bash
# E03: InferenceX #5068 engine parameters, native vLLM prefill and decode.
set -euo pipefail

role=${1:-}
case "$role" in
  prefill|decode|proxy) ;;
  *) echo "Usage: bash $0 {prefill|decode|proxy}" >&2; exit 2 ;;
esac

: "${PREFILL_IP:?Set PREFILL_IP to the prefill node private IP}"
: "${DECODE_IP:?Set DECODE_IP to the decode node private IP}"
: "${VLLM_API_KEY:?Set the same VLLM_API_KEY for prefill, decode and proxy}"
if [[ "$PREFILL_IP" == "$DECODE_IP" ]]; then
  echo "Use two distinct nodes, each with eight GPUs." >&2
  exit 2
fi
export VLLM_API_KEY

: "${LEASE_ID:?Use the same armed lease on both nodes}"
: "${IMAGE:?Set the verified local Docker image ID or repository digest}"
[[ "$LEASE_ID" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]] || { echo "Invalid lease ID" >&2; exit 2; }
[[ "$IMAGE" =~ (^sha256:|@sha256:)[0-9a-f]{64}$ ]] || { echo "Image must be pinned" >&2; exit 2; }
python3 - "$PREFILL_IP" "$DECODE_IP" <<'PY'
from ipaddress import IPv4Network, IPv4Address
import sys
networks = [IPv4Network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
if any(not any(IPv4Address(arg) in network for network in networks) for arg in sys.argv[1:]):
    raise SystemExit("P and D require private RFC1918 addresses")
PY

ip=$PREFILL_IP
[[ "$role" != decode ]] || ip=$DECODE_IP
ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$ip" >/dev/null
deadline=${EXPERIMENT_DEADLINE:-2026-12-04T07:00:00+08:00}
(( $(date +%s) < $(date -d "$deadline" +%s) - 900 )) || {
  echo "Not enough time remains in the GPU reservation" >&2; exit 2;
}
systemctl is-active --quiet "rsi-k31-cleanup-$LEASE_ID.timer" || {
  echo "Arm the experimental cleanup timer on this node first" >&2; exit 2;
}
docker image inspect "$IMAGE" >/dev/null
labels=(--label com.bestpracticesrsi.project=b300_kimi31pro
        --label "com.bestpracticesrsi.lease=$LEASE_ID")
name="rsi-k31-$LEASE_ID-e03-$role"
export PREFILL_IP DECODE_IP
export PREFILL_PORT=28181 DECODE_PORT=28182
export PROXY_HOST=$PREFILL_IP PROXY_PORT=28180

if [[ "$role" == proxy ]]; then
  exec docker run --pull never --rm -i --name "$name" "${labels[@]}" \
    --network host --entrypoint python3 \
    -e VLLM_API_KEY -e PREFILL_IP -e DECODE_IP -e PREFILL_PORT -e DECODE_PORT \
    -e PROXY_HOST -e PROXY_PORT -e PROXY_MAX_CONNECTIONS \
    -e PD_PREFILL_HOSTS -e PD_DECODE_HOSTS -e PD_PREFILL_AFFINITY "$IMAGE" - <<'PY'
import hashlib
import hmac
from ipaddress import IPv4Address, IPv4Network
from itertools import count
import logging
import os
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from starlette.responses import Response, StreamingResponse

token = "Bearer " + os.environ["VLLM_API_KEY"]
prefill_hosts = os.environ.get("PD_PREFILL_HOSTS", os.environ["PREFILL_IP"]).split(",")
decode_hosts = os.environ.get("PD_DECODE_HOSTS", os.environ["DECODE_IP"]).split(",")
hosts = prefill_hosts + decode_hosts
networks = [IPv4Network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
if len(prefill_hosts) != len(decode_hosts) or len(prefill_hosts) not in (1, 2):
    raise ValueError("Configure either one or two workers on both sides")
if len(set(hosts)) != len(hosts) or not all(
    any(IPv4Address(host) in network for network in networks) for host in hosts
):
    raise ValueError("Each worker requires a distinct private IPv4 address")
prefill_urls = [f"http://{host}:{os.environ['PREFILL_PORT']}" for host in prefill_hosts]
decode_urls = [f"http://{host}:{os.environ['DECODE_PORT']}" for host in decode_hosts]
prefill_affinity = os.environ.get("PD_PREFILL_AFFINITY", "session")
if prefill_affinity not in {"session", "parent", "parent-balanced"}:
    raise ValueError("PD_PREFILL_AFFINITY must be session, parent, or parent-balanced")
prefill_routes = OrderedDict()
prefill_route_limit = 65_536
prefill_in_flight = [0] * len(prefill_urls)
decode_in_flight = [0] * len(decode_urls)
decode_round = count()
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    connection_limit = int(os.environ.get("PROXY_MAX_CONNECTIONS", "100"))
    limits = httpx.Limits(max_connections=connection_limit,
                          max_keepalive_connections=min(20, connection_limit))
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(1800, connect=10), trust_env=False, limits=limits
    ) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


def authorized(request):
    if not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                               token.encode()):
        raise HTTPException(401, "Invalid API key")


def response_from(upstream):
    return Response(upstream.content, status_code=upstream.status_code,
                    media_type=upstream.headers.get("content-type"))


def remember_prefill(key, slot):
    prefill_routes[key] = slot
    if len(prefill_routes) > prefill_route_limit:
        prefill_routes.popitem(last=False)


def select_prefill(headers, request_id):
    session = headers.get("X-Correlation-ID")
    key = hashlib.blake2b((session or request_id).encode(), digest_size=8).digest()
    slot = int.from_bytes(key, "big") % len(prefill_urls)
    if prefill_affinity == "session":
        return slot

    prior_slot = prefill_routes.get(key)
    if prior_slot is not None:
        prefill_routes.move_to_end(key)
        return prior_slot

    parent = headers.get("X-Dynamo-Parent-Session-ID") if session else None
    parent_key = None
    if parent:
        parent_key = hashlib.blake2b(parent.encode(), digest_size=8).digest()
        parent_slot = prefill_routes.get(parent_key)
        if parent_slot is not None:
            prefill_routes.move_to_end(parent_key)
            remember_prefill(key, parent_slot)
            return parent_slot
        slot = int.from_bytes(parent_key, "big") % len(prefill_urls)

    if prefill_affinity == "parent-balanced":
        preferred_slot = slot
        slot = min(range(len(prefill_urls)),
                   key=lambda i: (prefill_in_flight[i], (i - preferred_slot) % len(prefill_urls)))
        if parent_key is not None:
            remember_prefill(parent_key, slot)

    if session:
        remember_prefill(key, slot)
    return slot


@app.get("/health")
async def health():
    for base in prefill_urls + decode_urls:
        try:
            response = await app.state.client.get(base + "/health", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(503, "A vLLM worker is not ready") from exc
    return {"status": "ok", "prefill": len(prefill_urls), "decode": len(decode_urls)}


@app.get("/v1/models")
async def models(request: Request):
    authorized(request)
    try:
        upstream = await app.state.client.get(
            decode_urls[0] + "/v1/models", headers={"Authorization": token}
        )
    except httpx.RequestError as exc:
        raise HTTPException(502, "Decode API unreachable") from exc
    return response_from(upstream)


@app.post("/v1/completions")
@app.post("/v1/chat/completions")
async def completions(request: Request):
    authorized(request)
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Expected JSON request body") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "Expected a JSON object")

    client = app.state.client
    path = request.url.path
    headers = {"Authorization": token, "X-Request-Id": uuid.uuid4().hex}
    warmup = dict(payload, stream=False)
    for field in ("stream_options", "min_tokens", "min_completion_tokens"):
        warmup.pop(field, None)
    if "max_completion_tokens" in warmup:
        warmup.pop("max_tokens", None)
        warmup["max_completion_tokens"] = 1
    else:
        warmup["max_tokens"] = 1
    warmup["kv_transfer_params"] = {
        "do_remote_decode": True, "do_remote_prefill": False,
        "remote_engine_id": None, "remote_block_ids": None,
        "remote_host": None, "remote_port": None,
    }

    p_slot = select_prefill(request.headers, headers["X-Request-Id"])
    prefill_in_flight[p_slot] += 1
    try:
        prefill = await client.post(prefill_urls[p_slot] + path, json=warmup, headers=headers)
        if prefill.is_error:
            return response_from(prefill)
        transfer = prefill.json().get("kv_transfer_params")
        if not isinstance(transfer, dict) or not transfer.get("do_remote_prefill"):
            raise HTTPException(502, "Prefill did not return remote KV metadata")
        payload["kv_transfer_params"] = transfer
    except (httpx.RequestError, ValueError) as exc:
        raise HTTPException(502, "P/D worker request failed") from exc
    finally:
        prefill_in_flight[p_slot] -= 1

    first = next(decode_round) % len(decode_urls)
    d_slot = min(range(len(decode_urls)),
                 key=lambda i: (decode_in_flight[i], (i - first) % len(decode_urls)))
    decode_in_flight[d_slot] += 1
    decode = None
    streaming = False
    try:
        outgoing = client.build_request("POST", decode_urls[d_slot] + path,
                                        json=payload, headers=headers)
        decode = await client.send(outgoing, stream=bool(payload.get("stream")))
        logger.info("prefill=%s decode=%s http_status=%s", p_slot, d_slot, decode.status_code)
        if not payload.get("stream") or decode.is_error:
            await decode.aread()
            return response_from(decode)
        streaming = True
        return StreamingResponse(
            relay_decode(decode, d_slot), status_code=decode.status_code,
            media_type=decode.headers.get("content-type", "text/event-stream"),
        )
    except httpx.RequestError as exc:
        raise HTTPException(502, "Decode worker request failed") from exc
    finally:
        if not streaming:
            decode_in_flight[d_slot] -= 1
            if decode is not None:
                await decode.aclose()


async def relay_decode(response, slot):
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        decode_in_flight[slot] -= 1
        await response.aclose()


uvicorn.run(app, host=os.environ["PROXY_HOST"], port=int(os.environ["PROXY_PORT"]))
PY
fi

usage=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if ! awk 'NF == 1 && $1 ~ /^[0-9]+$/ {count++; if ($1 >= 1024) used++} END {exit (count != 8 || used != 0)}' <<< "$usage"; then
  echo "All eight GPUs must be free before launch" >&2; exit 2
fi
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || {
  echo "Existing GPU compute processes detected" >&2; exit 2;
}
: "${UCX_NET_DEVICES:?Set each node to its validated UCX RDMA devices}"
: "${MODEL_DIR:?Set MODEL_DIR to the same Kimi-K3.1-Pro checkpoint revision on both nodes}"
MODEL_DIR=$(realpath "$MODEL_DIR")
[[ -r "$MODEL_DIR/config.json" ]] || { echo "Missing $MODEL_DIR/config.json" >&2; exit 2; }

spec_args=()
draft_mount=()
case "${ENABLE_DSPARK:-1}" in
  1)
    : "${DRAFT_MODEL_DIR:?Set the verified local DSpark checkpoint path}"
    draft_dir=$(realpath "$DRAFT_MODEL_DIR")
    [[ -r "$draft_dir/config.json" ]] || { echo "Missing $draft_dir/config.json" >&2; exit 2; }
    draft_mount=(--mount "type=bind,src=$draft_dir,dst=/draft,readonly")
    draft_tokens=${DSPARK_NUM_TOKENS:-4}
    [[ "$draft_tokens" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid draft token count" >&2; exit 2; }
    spec_args=(--speculative-config "{\"model\":\"/draft\",\"method\":\"dspark\",\"num_speculative_tokens\":${draft_tokens},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}")
    ;;
  0) ;;
  *) echo "ENABLE_DSPARK must be 0 or 1" >&2; exit 2 ;;
esac

if [[ "$role" == prefill ]]; then
  ip=$PREFILL_IP
  port=$PREFILL_PORT
  kv_role=kv_producer
  max_num_seqs=32
  gpu_memory_utilization=0.97
  prefix_caching=--enable-prefix-caching
  export VLLM_ENABLE_GEMM_RS=1
  role_args=(--enforce-eager --enable-expert-parallel
             --moe-backend deep_gemm_mega_moe --long-prefill-token-threshold "${LONG_PREFILL_THRESHOLD:-4096}"
             --kernel-config '{"sparse_indexer_topk_backend":"deep_select"}')
  if [[ "${LONG_PREFILL_ADAPTIVE:-0}" == 1 ]]; then
    role_args+=(--long-prefill-token-threshold-adaptive)
  fi
else
  ip=$DECODE_IP
  port=$DECODE_PORT
  kv_role=kv_consumer
  max_num_seqs=${DECODE_MAX_NUM_SEQS:-128}
  [[ "$max_num_seqs" =~ ^[1-9][0-9]*$ ]] || {
    echo "DECODE_MAX_NUM_SEQS must be a positive integer" >&2; exit 2;
  }
  gpu_memory_utilization=0.96
  # The frozen runtime can assert while merging a partial local hit with a remote hit.
  prefix_caching=--no-enable-prefix-caching
  export VLLM_ENABLE_GEMM_RS=0
  role_args=()
  if [[ "${ENABLE_DSPARK:-1}" == 1 ]]; then
    graph_step=$((4 * (draft_tokens + 1)))
    # The wide specialized MoE kernel exceeds the available SMs on these GPUs.
    graph_cap=${DECODE_GRAPH_MAX_TOKENS:-$((64 / graph_step * graph_step))}
    [[ "$graph_cap" =~ ^[1-9][0-9]*$ ]] && (( graph_cap % graph_step == 0 )) || {
      echo "DECODE_GRAPH_MAX_TOKENS must be a positive multiple of $graph_step" >&2; exit 2;
    }
    graph_sizes=$(seq -s, "$graph_step" "$graph_step" "$graph_cap")
    role_args=(--additional-config '{"decode_backend":"latency_specialized"}'
               --use-replayssm --max-cudagraph-capture-size "$graph_cap"
               --compilation-config "{\"cudagraph_capture_sizes\":[${graph_sizes}]}")
  fi
  if [[ "${DECODE_CUDAGRAPH_METRICS:-0}" == 1 ]]; then
    role_args+=(--cudagraph-metrics)
  fi
fi

batch_args=()
if [[ -n "${MAX_BATCH_TOKENS:-}" ]]; then
  batch_args=(--max-num-batched-tokens "$MAX_BATCH_TOKENS")
fi

kv_config=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"enable_cross_layers_blocks":false}}' "$kv_role")
if [[ "$role" == prefill && -n "${PREFILL_CPU_KV_GIB:-}" ]]; then
  [[ "$PREFILL_CPU_KV_GIB" =~ ^[1-9][0-9]{0,3}$ ]] || {
    echo "PREFILL_CPU_KV_GIB must be a positive whole number of GiB" >&2; exit 2;
  }
  cpu_kv_bytes=$(( PREFILL_CPU_KV_GIB * 1024 * 1024 * 1024 ))
  kv_config=$(printf '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[%s,{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":%s}}]}}' \
    "$kv_config" "$cpu_kv_bytes")
fi

export VLLM_NIXL_SIDE_CHANNEL_HOST=$ip
export VLLM_NIXL_SIDE_CHANNEL_PORT=28202
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_DIRECT_DCP_A2A=1
export VLLM_USE_DIRECT_DCP_Q_GATHER=1
export VLLM_USE_DIRECT_DCP_KV_GATHER=1
export VLLM_ALLREDUCE_USE_FLASHINFER=1
export VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=0
export VLLM_USE_NCCL_SYMM_MEM=0
export TOKENSPEED_MLA_FP16_PARTIALS=0
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export UCX_NET_DEVICES
export UCX_MEMTYPE_REG_WHOLE=${UCX_MEMTYPE_REG_WHOLE:-n}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}
export NCCL_MNNVL_ENABLE=${NCCL_MNNVL_ENABLE:-0}
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-1}

rdma_args=()
for device in /dev/infiniband/*; do
  [[ ! -c "$device" ]] || rdma_args+=(--device "$device")
done
(( ${#rdma_args[@]} > 0 )) || { echo "No RDMA devices present" >&2; exit 2; }

cache_mount=()
if [[ -n "${COMPILE_CACHE_DIR:-}" ]]; then
  compile_cache=$(realpath "$COMPILE_CACHE_DIR")
  [[ -d "$compile_cache" && -w "$compile_cache" ]] || {
    echo "Create a writable, role-specific compile cache directory before launch" >&2; exit 2;
  }
  cache_mount=(--mount "type=bind,src=$compile_cache,dst=/root/.cache")
fi

exec docker run --pull never --rm --name "$name" "${labels[@]}" --network host --ipc host \
  --gpus all --user 0:0 --cap-add IPC_LOCK --ulimit memlock=-1:-1 "${rdma_args[@]}" \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" "${draft_mount[@]}" "${cache_mount[@]}" \
  -e HOME=/root \
  -e VLLM_API_KEY -e VLLM_NIXL_SIDE_CHANNEL_HOST -e VLLM_NIXL_SIDE_CHANNEL_PORT \
  -e VLLM_SSM_CONV_STATE_LAYOUT -e VLLM_USE_V2_MODEL_RUNNER \
  -e VLLM_USE_DIRECT_DCP_A2A -e VLLM_USE_DIRECT_DCP_Q_GATHER -e VLLM_USE_DIRECT_DCP_KV_GATHER \
  -e VLLM_ALLREDUCE_USE_FLASHINFER -e VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB \
  -e VLLM_USE_NCCL_SYMM_MEM -e VLLM_ENABLE_GEMM_RS -e TOKENSPEED_MLA_FP16_PARTIALS \
  -e VLLM_ENGINE_READY_TIMEOUT_S -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS \
  -e VLLM_WORKER_MULTIPROC_METHOD -e UCX_NET_DEVICES -e UCX_MEMTYPE_REG_WHOLE \
  -e HF_HUB_OFFLINE -e TRANSFORMERS_OFFLINE \
  -e UCX_TLS -e UCX_IB_GID_INDEX -e UCX_LOG_LEVEL -e NCCL_DEBUG -e NCCL_NET_PLUGIN \
  -e NCCL_P2P_LEVEL -e NCCL_CUMEM_ENABLE -e NCCL_MNNVL_ENABLE -e NCCL_NVLS_ENABLE \
  --entrypoint vllm "$IMAGE" serve /model \
  --host "$ip" --port "$port" --served-model-name "${SERVED_MODEL_NAME:-moonshotai/Kimi-K3.1-Pro}" \
  --load-format "${LOAD_FORMAT:-fastsafetensors}" \
  --tensor-parallel-size 8 --decode-context-parallel-size 8 \
  --dcp-comm-backend a2a --cp-kv-cache-interleave-size 1 \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
  --mamba-cache-dtype float32 --mamba-ssm-cache-dtype float32 \
  --language-model-only --trust-remote-code --enable-request-id-headers \
  --reasoning-parser kimi_k3 --enable-auto-tool-choice --tool-call-parser kimi_k3 \
  --no-enable-flashinfer-autotune "$prefix_caching" --stream-interval "${STREAM_INTERVAL:-1}" \
  --override-generation-config '{"temperature":1.0,"top_p":0.95}' \
  --max-model-len "${MAX_MODEL_LEN:-1048576}" --enable-chunked-prefill \
  --max-num-seqs "${MAX_NUM_SEQS:-$max_num_seqs}" "${batch_args[@]}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-$gpu_memory_utilization}" \
  --kv-transfer-config "$kv_config" "${spec_args[@]}" "${role_args[@]}"
