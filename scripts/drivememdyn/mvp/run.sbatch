#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=core-mvp01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/pr0201/drivememdyn/runtime/core-mvp01-%j.log
#SBATCH --open-mode=append
set -Eeuo pipefail
umask 077
ulimit -c 0
trap 'rc=$?; echo "CORE MVP v0.1 launcher exit=$rc"' EXIT
[[ ${MVP_AUDIT_OK:?Check shared writers, locks, quota and peak first} == yes ]]
[[ ${MVP_OTHER_NEW_UPPER_BYTES:?Audited allocated upper bound} =~ ^[1-9][0-9]{10,11}$ ]]
(( MVP_OTHER_NEW_UPPER_BYTES >= 36000000000 && MVP_OTHER_NEW_UPPER_BYTES + 67108864 <= 300000000000 ))
[[ ${SLURM_JOB_ID:?} =~ ^[1-9][0-9]*$ && ${SLURM_RESTART_COUNT:-0} == 0 ]]
[[ ${SLURM_NNODES:?} == 1 && ${SLURM_NTASKS:?} == 1 && ${SLURM_CPUS_PER_TASK:?} == 1 ]]
[[ -z ${SLURM_JOB_GPUS:-} && $(id -un) == pr0201 && $(hostname -s) != slurm-master01 ]]
uid=$(id -u)
[[ $uid =~ ^[1-9][0-9]*$ && $uid == "$(id -ru)" ]]
cd -- "${SLURM_SUBMIT_DIR:?}"
[[ ${MVP_REV:?} =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) == "$MVP_REV" ]]
[[ $(git rev-parse --show-toplevel) == "$(pwd -P)" ]]
branch=$(git branch --show-current)
dirty=$(git status --porcelain --untracked-files=all)
[[ -z $branch && -z $dirty ]]
R=/scratch/pr0201/drivememdyn/runtime
[[ $(realpath -e "$R") == "$R" && -x "$R/envs/drivesuprim39/bin/python" ]]
for lock in core-b1.lock h1-spatial.lock; do
    [[ -f $R/$lock && -O $R/$lock && ! -L $R/$lock ]]
    exec {fd}<"$R/$lock"
    flock -sn "$fd"
done
log="$R/core-mvp01-$SLURM_JOB_ID.log"
prior=("$R"/core-mvp01-*)
[[ ${#prior[@]} == 1 && ${prior[0]} == "$log" && -f $log && ! -L $log && -O $log && ! -s $log ]]
echo "CORE_REV=$MVP_REV JOB=$SLURM_JOB_ID HOST=$(hostname -s) OTHER_UPPER_BYTES=$MVP_OTHER_NEW_UPPER_BYTES"
lfs quota -u "$uid" /scratch | awk '$1=="/scratch" && $2~/^[0-9]+$/ && $3~/^[0-9]+$/ && $3-$2>=65536 {ok=1} END{exit !ok}'
df -B1 --output=avail "$R" | awk '$1~/^[0-9]+$/ && $1>=67108864 {ok=1} END{exit !ok}'
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
grep -m1 '^model name' /proc/cpuinfo
"$R/envs/drivesuprim39/bin/python" -IBu scripts/drivememdyn/mvp/run.py
dirs=("$R"/core-mvp01-"$SLURM_JOB_ID".*/)
[[ ${#dirs[@]} == 1 && -f ${dirs[0]}verified.json ]]
usage=$(du -B1 -s -- "${dirs[0]}" "$log")
printf 'ALLOCATED_BYTES\n%s\n' "$usage"
(( $(awk '{s+=$1} END {printf "%.0f",s}' <<< "$usage") <= 67108864 ))
