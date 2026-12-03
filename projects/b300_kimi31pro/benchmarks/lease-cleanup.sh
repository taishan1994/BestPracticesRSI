#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! "$2" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]]; then
  echo "Usage: bash $0 {arm|release} LEASE_ID" >&2
  exit 2
fi

lease=$2
unit="rsi-k31-cleanup-$lease"
project_label="com.bestpracticesrsi.project=b300_kimi31pro"
lease_label="com.bestpracticesrsi.lease=$lease"

case "$1" in
  arm)
    cutoff=${EXPERIMENT_DEADLINE:-2026-12-04T07:00:00+08:00}
    cutoff_epoch=$(date -d "$cutoff" +%s)
    cleanup_epoch=$((cutoff_epoch - 300))
    if (( cleanup_epoch <= $(date +%s) )); then
      echo "Too late to arm cleanup for this reservation." >&2
      exit 2
    fi
    calendar=$(date -u -d "@$cleanup_epoch" "+%Y-%m-%d %H:%M:%S UTC")
    systemd-run --unit="$unit" --on-calendar="$calendar" \
      --timer-property=AccuracySec=1s /bin/bash "$(realpath "$0")" release "$lease"
    systemctl is-active "$unit.timer"
    printf 'Tag every experimental container with --label %s --label %s\n' \
      "$project_label" "$lease_label"
    ;;
  release)
    running=$(docker container ls -q --filter "label=$project_label" --filter "label=$lease_label")
    if [[ -n "$running" ]]; then
      mapfile -t containers <<< "$running"
      docker container stop --timeout 20 "${containers[@]}"
    fi
    remaining=$(docker container ls -q --filter "label=$project_label" --filter "label=$lease_label")
    if [[ -n "$remaining" ]]; then
      printf 'Experimental containers still running:\n%s\n' "$remaining" >&2
      exit 1
    fi
    hostname
    date -Is
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader
    ;;
  *)
    echo "Usage: bash $0 {arm|release} LEASE_ID" >&2
    exit 2
    ;;
esac
