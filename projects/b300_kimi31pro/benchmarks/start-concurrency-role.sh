#!/usr/bin/env bash
# Start one role of the concurrency experiment under an armed lease.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash $0 {replica|replica-proxy|prefill|decode|pd-proxy} ROOT NODE_A NODE_B CONFIG_OR_DASH" >&2
  exit 2
fi
role=$1
root=$(realpath "$2")
node_a=$3
node_b=$4
config=$5
: "${LEASE_ID:?Set the experimental lease ID}"
: "${EXPERIMENT_DEADLINE:?Set the authorized experiment deadline}"
[[ "$LEASE_ID" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]]
[[ -r "$root/.api-key" ]]
systemctl is-active --quiet "rsi-k31-cleanup-$LEASE_ID.timer"
(( $(date +%s) < $(date -d "$EXPERIMENT_DEADLINE" +%s) - 900 ))

bench=$(cd "$(dirname "$0")" && pwd)
export VLLM_API_KEY=$(cat "$root/.api-key")
export IMAGE=sha256:2ba2baab3fe6edc0573662584b47d1e1a4a1ba2dd76db31acf0a12221c6ef1ba
export PREFILL_IP=$node_a DECODE_IP=$node_b
export PROXY_MAX_CONNECTIONS=${PROXY_MAX_CONNECTIONS:-1024}

case "$role" in
  replica)
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
      awk '$1 != 0 {fail=1} END {exit (NR != 8 || fail)}'
    config=$(realpath "$config")
    [[ "$config" == "$root/"* && "$(basename "$config")" == experiment-compose.json ]]
    # Confirm the explicit lease labels before creating any container.
    if [[ -n "${REPLICA_PORT:-}" ]]; then
      [[ "$REPLICA_PORT" =~ ^2818[1-4]$ ]]
      ip -4 -o addr show scope global | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$node_a" >/dev/null
    fi
    "${PYTHON_BIN:-/opt/aiext/bin/python3.12}" - "$config" "$LEASE_ID" "$node_a" "$node_b" "${REPLICA_PORT:-}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    services = json.load(stream)["services"].values()
expected = {"com.bestpracticesrsi.project": "b300_kimi31pro",
            "com.bestpracticesrsi.lease": sys.argv[2]}
if not services or not all(service.get("pull_policy") == "never"
                           and all(service["labels"].get(k) == v for k, v in expected.items())
                           for service in services):
    raise SystemExit("Compose services must carry the active lease and use local images")
ports = [port for service in services for port in service.get("ports", [])]
allowed = ({f"{sys.argv[3]}:{sys.argv[5]}:19180"} if sys.argv[5]
           else {f"{sys.argv[3]}:28181:19180", f"{sys.argv[4]}:28182:19180"})
if len(ports) != 1 or ports[0] not in allowed:
    raise SystemExit("Expected exactly one private experimental replica port")
PY
    exec docker compose -f "$config" up -d
    ;;
  replica-proxy)
    ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$node_a" >/dev/null
    [[ -z "$(ss -H -ltn '( sport = :28180 )')" ]]
    export REPLICA_A_IP=$node_a REPLICA_B_IP=$node_b
    exec docker run --rm --pull never --network host \
      --name "rsi-k31-$LEASE_ID-dual-proxy" \
      --label com.bestpracticesrsi.project=b300_kimi31pro \
      --label "com.bestpracticesrsi.lease=$LEASE_ID" \
      -e VLLM_API_KEY -e REPLICA_A_IP -e REPLICA_B_IP -e REPLICA_HOSTS -e PROXY_MAX_CONNECTIONS \
      --mount "type=bind,src=$bench/replica_proxy.py,dst=/replica_proxy.py,readonly" \
      --entrypoint python3 "$IMAGE" /replica_proxy.py
    ;;
  prefill|decode|pd-proxy)
    [[ "$role" != pd-proxy ]] || role=proxy
    export MODEL_DIR=${MODEL_DIR:-/data/b300/models/Kimi-K3.1-Pro}
    export DRAFT_MODEL_DIR=${DRAFT_MODEL_DIR:-/data/b300/models/Kimi-K3.1-Pro-DSpark}
    export DSPARK_NUM_TOKENS=${DSPARK_NUM_TOKENS:-2}
    export UCX_TLS=${UCX_TLS:-rc,cuda_copy,cuda_ipc,self}
    export UCX_IB_GID_INDEX=${UCX_IB_GID_INDEX:-3}
    if [[ "$role" != proxy ]]; then
      : "${UCX_NET_DEVICES:?Set the RoCE devices verified for this pair}"
      if [[ -n "${COMPILE_CACHE_DIR:-}" ]]; then
        mkdir -p -- "$COMPILE_CACHE_DIR"
      fi
    fi
    exec bash "$bench/launch-native-1p1d.sh" "$role"
    ;;
  *)
    echo "Unknown experiment role: $role" >&2
    exit 2
    ;;
esac
