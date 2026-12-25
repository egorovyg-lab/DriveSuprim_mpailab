#!/usr/bin/env bash
# Only an explicit user sbatch runs this; no follow-up submissions.
#SBATCH --partition=batch
#SBATCH --job-name=e9-cross
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn18
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/e9-bootstrap-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
trap 'rc=$?; echo "E9 launcher exit=$rc"' EXIT
: "${SLURM_JOB_ID:?Use sbatch}"
: "${SLURM_SUBMIT_DIR:?Submit from clean Core root}"
: "${E9_REV:?Full accepted Core revision}"
: "${E7_REFERENCE:?Absolute clean detached 7f1d938 checkout}"
: "${E9_PREFLIGHT:?Absolute accepted E9 summary JSON}"
: "${E9_PREFLIGHT_SHA256:?External summary SHA256}"
: "${E9_OTHER_NEW_UPPER_BYTES:?Audited upper bound ALL other new data incl E5/E7}"
: "${E9_AUDIT_OK:?Set yes only after current disk/concurrency audit}"
test "$E9_AUDIT_OK" = yes
test "$(id -un)" = pr0201
test "$(hostname -s)" != slurm-master01
test "$(hostname -s)" != cn18
test "${SLURM_NNODES:-}" = 1
test "${SLURM_NTASKS:-}" = 1
test "${SLURM_CPUS_PER_TASK:-}" = 1
: "${SLURM_JOB_GPUS:?Need one allocated GPU}"
: "${CUDA_VISIBLE_DEVICES:?Keep Slurm visibility}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && "$CUDA_VISIBLE_DEVICES" != -1 ]]
[[ "$SLURM_JOB_GPUS" != *,* ]]
[[ "$E9_REV" =~ ^[0-9a-f]{40}$ && "$E9_PREFLIGHT_SHA256" =~ ^[0-9a-f]{64}$ ]]
[[ "$E9_OTHER_NEW_UPPER_BYTES" =~ ^[0-9]+$ ]]
base=/scratch/pr0201/drivememdyn
runtime="$base/runtime"
cd -- "$SLURM_SUBMIT_DIR"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git rev-parse HEAD)" = "$E9_REV"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(realpath -e "$E7_REFERENCE")" = "$E7_REFERENCE"
test "$(git -C "$E7_REFERENCE" rev-parse HEAD)" = 7f1d938bac8140ab028ac540ecf9c8d1157efa20
test -z "$(git -C "$E7_REFERENCE" branch --show-current)"
test -z "$(git -C "$E7_REFERENCE" status --porcelain --untracked-files=all)"
test "$(realpath -e "$E9_PREFLIGHT")" = "$E9_PREFLIGHT"
test "$(sha256sum "$E9_PREFLIGHT" | cut -d ' ' -f1)" = "$E9_PREFLIGHT_SHA256"
test "$(realpath -e "$runtime")" = "$runtime"
python="$runtime/envs/drivesuprim39/bin/python"
test -x "$python"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
set -C
exec >"$runtime/e9-launch-${SLURM_JOB_ID}.log" 2>&1
set +C
echo "CORE_REV=$E9_REV REFERENCE_REV=7f1d938bac8140ab028ac540ecf9c8d1157efa20"
# Coordinate with E7 and E9. The audit must also exclude noncooperating writers.
for lock in e7-phase.lock e9-cross.lock; do
    test ! -L "$runtime/$lock"
    if [[ -e "$runtime/$lock" ]]; then
        test -f "$runtime/$lock"
        test "$(stat -c '%u' "$runtime/$lock")" = "$(id -u)"
    fi
done
exec 8>>"$runtime/e7-phase.lock"
flock -n 8 || { echo 'STOP: E7 phase active'; exit 1; }
exec 9>>"$runtime/e9-cross.lock"
flock -n 9 || { echo 'STOP: E9 stage active'; exit 1; }
quota="$(lfs quota -u pr0201 /scratch)"
printf '%s\n' "$quota"
free_kib="$(awk '$1 == "/scratch" {gsub(/\*/, "", $2); printf "%.0f\n", $3-$2}' <<< "$quota")"
[[ "$free_kib" =~ ^[0-9]+$ ]]
(( free_kib >= 64000000 )) || { echo 'STOP: soft quota reserve below 65.536 GB'; exit 1; }
run="$(mktemp -d "$runtime/e9-cross-${SLURM_JOB_ID}.XXXXXXXX")"
echo "RUN_DIR=$run"
ulimit -c 0
export NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
# Private, retained scratch outside accepted payload. No shared or tmpfs writes.
cache="$(mktemp -d "$runtime/e9-cache-${SLURM_JOB_ID}.XXXXXXXX")"
echo "CACHE_DIR=$cache"
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib" TORCH_HOME="$cache/torch"
export CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/extensions"
export E9_CACHE="$cache"
unset PYTHONHOME ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
"$python" -Bu scripts/drivememdyn/e9/cross.py extract "$run" --block-size 256
lfs quota -u pr0201 /scratch
