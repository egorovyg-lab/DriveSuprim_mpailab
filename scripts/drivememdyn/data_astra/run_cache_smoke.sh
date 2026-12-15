#!/usr/bin/env bash
# One offline scene, paired diagnostic probes. No user-supplied overrides.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ $# == 0 && "$(hostname -s)" == astra && "$(id -un)" == egorov ]] || { echo "Expected egorov@astra, no arguments" >&2; exit 1; }
branch=$(git branch --show-current) || exit 1
status=$(git status --porcelain) || exit 1
[[ "$branch" == DriveMemDyn-DataAstra && -z "$status" ]] || { echo "Expected clean DataAstra checkout" >&2; exit 1; }
base=/auto/ws/diffusiondrive_workspace/exp_v2
out=$(mktemp -d "$base/dataastra-a53b.XXXXXXXX")
echo "RUN_DIR=$out"
git rev-parse HEAD | tee "$out/revision"
docker container inspect --format '{{.Image}}' egorov_drivesuprim | tee "$out/image_id"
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
  navsim/planning/simulation/planner/pdm_planner/observation/pdm_observation.py
  navsim/planning/simulation/planner/pdm_planner/observation/pdm_occupancy_map.py
  navsim/planning/simulation/planner/pdm_planner/utils/pdm_array_representation.py
  navsim/planning/simulation/planner/pdm_planner/utils/pdm_path.py
  navsim/traffic_agents_policies/log_replay_traffic_agents.py
)
sha256sum "${files[@]}" > "$out/sources.sha256"
dest="/workspace/exp_v2/${out##*/}"
run=(docker exec -i -u "$(id -u):$(stat -c %g "$out")" -w /workspace/DriveSuprim -e "HOME=$dest" -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= -e PYTHONHASHSEED=0 egorov_drivesuprim)
"${run[@]}" sha256sum -c - < "$out/sources.sha256"
"${run[@]}" /opt/conda/envs/drivesuprim/bin/python -Bu - "$dest" < "$script" 2>&1 | tee "$out/run.log"
test -s "$out/environment.json"
test -s "$out/probes.json"
test -s "$out/verified.json"
echo "A5.3b ONE MEMORY CACHE PASS (offline content + 10 probe pairs only)"
