#!/usr/bin/env bash
# Single offline engineering probe; no overrides for tokens, split, or scorer.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ $# == 0 && "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra, no arguments" >&2; exit 1; }
[[ "$(git branch --show-current)" == DriveMemDyn-DataAstra && -z "$(git status --porcelain)" ]] || { echo "Expected clean DataAstra checkout" >&2; exit 1; }
base=/auto/ws/diffusiondrive_workspace/exp_v2
out=$(mktemp -d "$base/dataastra-a53.XXXXXXXX")
echo "RUN_DIR=$out"
git rev-parse HEAD | tee "$out/revision"
script=scripts/drivememdyn/data_astra/cache_smoke.py
sha256sum "$script" scripts/drivememdyn/data_astra/run_cache_smoke.sh > "$out/launcher.sha256"
files=(
  navsim/common/dataclasses.py
  navsim/common/enums.py
  navsim/planning/metric_caching/metric_cache.py
  navsim/planning/metric_caching/metric_cache_processor.py
  navsim/planning/scenario_builder/navsim_scenario.py
  navsim/planning/script/config/common/default_common.yaml
  navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml
  navsim/evaluate/pdm_score.py
  navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py
  navsim/planning/simulation/planner/pdm_planner/simulation/pdm_simulator.py
  navsim/traffic_agents_policies/log_replay_traffic_agents.py
)
sha256sum "${files[@]}" > "$out/sources.sha256"
dest="/workspace/exp_v2/${out##*/}"
run=(docker exec -i -u "$(id -u):$(stat -c %g "$out")" -w /workspace/DriveSuprim -e "HOME=$dest" -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= -e PYTHONHASHSEED=0 egorov_drivesuprim)
"${run[@]}" sha256sum -c - < "$out/sources.sha256"
"${run[@]}" /opt/conda/envs/drivesuprim/bin/python -Bu - "$dest" < "$script" 2>&1 | tee "$out/run.log"
test -s "$out/verified.json"
echo "A5.3 ONE MEMORY CACHE PASS (offline probe only)"
