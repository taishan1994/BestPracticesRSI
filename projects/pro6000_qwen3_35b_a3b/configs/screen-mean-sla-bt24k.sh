#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/screen-mean-sla-anchor.sh" "$@" bt24k
