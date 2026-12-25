#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=temporal-t5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/temporal-t5-bootstrap-%j.log
#SBATCH --open-mode=append
# User only, after independent review and fresh budget/writer/quota audit:
# sbatch --export=ALL,TEMPORAL_REV=<full accepted SHA>,T5_AUDIT_OK=yes,T5_OTHER_UPPER_BYTES=<allocated upper bound> scripts/drivememdyn/temporal/run_t5.sbatch
# No run, data or labels are accessed by --check-sources or synthetic tests.
set -Eeuo pipefail
umask 077
ulimit -c 0
trap 'rc=$?; echo "T5 launcher exit=$rc"' EXIT
R=/scratch/pr0201/drivememdyn/runtime
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "$(realpath -e "$R")" = "$R"
[[ "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ && "${TEMPORAL_REV:?}" =~ ^[0-9a-f]{40}$ ]]
test "${SLURM_NNODES:?}:${SLURM_NTASKS:?}:${SLURM_CPUS_PER_TASK:?}" = 1:1:1
test -z "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}"
test "${SLURM_GPUS:-0}" = 0
test "${SLURM_GPUS_ON_NODE:-0}" = 0
test "${T5_AUDIT_OK:?}" = yes
[[ "${T5_OTHER_UPPER_BYTES:?}" =~ ^[1-9][0-9]{10,11}$ ]]
(( T5_OTHER_UPPER_BYTES >= 68000000000 && T5_OTHER_UPPER_BYTES <= 299000000000 ))
cd -- "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$TEMPORAL_REV"
test -z "$(git status --porcelain --untracked-files=all)"
cmp -s "$0" scripts/drivememdyn/temporal/run_t5.sbatch
export T5_CORE="$HOME/.worktrees/DriveMemDyn-d2cb78362c1d"
export E7_REFERENCE="$HOME/.worktrees/DriveMemDyn-DataAstra-7f1d938bac81"
# Existing writer locks plus own admission; audit covers all other tracks.
for f in "$R/e7-phase.lock" "$R/e9-cross.lock" "$R/temporal-t5.lock"; do
    test ! -L "$f"
    if test -e "$f"; then
        test -f "$f" && test "$(stat -c '%u' "$f")" = "$(id -u)" || exit 1
    fi
done
exec 7>>"$R/temporal-t5.lock"
flock -n 7 || { echo "STOP: T5 active"; exit 1; }
exec 8>>"$R/e7-phase.lock"
flock -n 8 || { echo "STOP: E7 active"; exit 1; }
exec 9>>"$R/e9-cross.lock"
flock -n 9 || { echo "STOP: E9 active"; exit 1; }
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
(( free_kib >= 1000000 ))
run="$(mktemp -d "$R/t5-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$run"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export TMPDIR="$run" XDG_CACHE_HOME="$run" TORCH_HOME="$run/torch"
"$R/envs/drivesuprim39/bin/python" -B scripts/drivememdyn/temporal/t5.py "$run"
echo "T5 CPU PASS"
