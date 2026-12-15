#!/usr/bin/env bash
# Four fixed bank episodes only. No path, token, GPU or protocol overrides.
set -euo pipefail
umask 077
[[ $# == 0 ]] || { echo "No arguments permitted" >&2; exit 1; }
cd "$(dirname "$0")/../../.."
exec python3 -B scripts/drivememdyn/data_astra/a8_run.py
