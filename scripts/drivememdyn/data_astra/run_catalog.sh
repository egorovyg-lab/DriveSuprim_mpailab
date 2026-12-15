#!/usr/bin/env bash
# A7 only. Does not launch a container, generate caches, invoke scorer or use GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ $# == 0 ]] || { echo "No arguments permitted" >&2; exit 1; }
[[ "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra" >&2; exit 1; }
exec python3 -B scripts/drivememdyn/data_astra/catalog_run.py
