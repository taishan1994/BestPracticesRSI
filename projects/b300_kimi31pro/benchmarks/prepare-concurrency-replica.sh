#!/usr/bin/env bash
# Prepare an isolated KSEO replica, then emit the validated experimental Compose path.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash $0 KSEO_SOURCE FRESH_RUN_ROOT PRIVATE_IP REPLICA_PORT POOL_GIB" >&2
  exit 2
fi
source_dir=$(realpath "$1")
root=$(realpath -m "$2")
bind=$3
port=$4
pool=$5
python=${PYTHON_BIN:-/opt/aiext/bin/python3.12}
image=sha256:2ba2baab3fe6edc0573662584b47d1e1a4a1ba2dd76db31acf0a12221c6ef1ba
: "${LEASE_ID:?Set the experimental lease ID}"
: "${EXPERIMENT_DEADLINE:?Set the authorized experiment deadline}"
[[ "$port" =~ ^2818[1-4]$ && "$pool" =~ ^[1-9][0-9]*$ ]]
[[ "$LEASE_ID" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]]
systemctl is-active --quiet "rsi-k31-cleanup-$LEASE_ID.timer"
(( $(date +%s) < $(date -d "$EXPERIMENT_DEADLINE" +%s) - 1800 ))
ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$bind" >/dev/null
[[ -z "$(ss -H -ltn "( sport = :$port )")" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
  awk '$1 != 0 {fail=1} END {exit (NR != 8 || fail)}'

available=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( available < pool + 776 )); then
  echo "Available host RAM ($available GiB) is insufficient for the selected pool ($pool GiB)." >&2
  exit 2
fi
for reference in "$image" bitnamilegacy/etcd:3.6.1 nats:2.11.4; do
  docker image inspect "$reference" >/dev/null
done

mkdir -- "$root"
"$python" - "$source_dir" "$root" "$pool" "$image" <<'PY'
import json
from pathlib import Path
import sys

source, root = map(Path, sys.argv[1:3])
config = json.loads((source / "e01-original-config.json").read_text())
config["image"] = sys.argv[4]
config["pool"]["size_gib"] = int(sys.argv[3])
config["model"]["manifest"] = str(source / "model-files.json")
config["engine"]["speculative"]["draft_model"]["manifest"] = str(source / "draft-model-files.json")
(root / "replica-config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
run=$("$python" "$source_dir/manage.py" prepare --config "$root/replica-config.json" --task-root "$root")
"$python" "$run/assets/manage.py" preflight --run-dir "$run" > "$root/preflight.json"
"$python" "$(dirname "$0")/render-kseo-replica.py" "$run" --bind "$bind" --port "$port" --lease "$LEASE_ID" > "$run/experiment-compose.json"
docker compose -f "$run/experiment-compose.json" config --quiet
printf '%s\n' "$run/experiment-compose.json"
