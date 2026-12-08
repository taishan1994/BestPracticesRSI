#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/verify-mean-sla-pair.sh" bt16k "$@"
