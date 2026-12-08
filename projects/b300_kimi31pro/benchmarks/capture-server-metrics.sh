#!/usr/bin/env bash
# Capture scheduler and GPU measurements on the reserved nodes during topology runs.
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: bash $0 PRIVATE_NODE_IP EMPTY_OUTPUT_DIRECTORY" >&2
  exit 2
fi
bind=$1
out=$2
ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -Fx "$bind" >/dev/null
deadline=${EXPERIMENT_DEADLINE:-2026-12-04T07:00:00+08:00}
cutoff=$(( $(date -d "$deadline" +%s) - 300 ))
mkdir -- "$out"

while (( $(date +%s) < cutoff )); do
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,noheader,nounits >> "$out/gpu.csv" 2>> "$out/errors.log" || true
  for port in 28180 28181 28182 28183 28184; do
    metrics="$out/$stamp-$port.prom"
    if curl --noproxy '*' --fail --silent --max-time 2 "http://$bind:$port/metrics" > "$metrics.tmp"; then
      if grep -Eq '^# (HELP|TYPE) ' "$metrics.tmp"; then
        mv -- "$metrics.tmp" "$metrics"
      fi
    fi
    rm -f -- "$metrics.tmp"
  done
  sleep 15
done
