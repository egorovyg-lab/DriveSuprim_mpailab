#!/usr/bin/env bash
# Only from gpu.sbatch or cpu.sbatch; never submits a job.
set -Eeuo pipefail
umask 077
ulimit -c 0
stage=${1:?Missing stage}
trap 'rc=$?; echo "CORE M5 $stage launcher exit=$rc"' EXIT
export LC_ALL=C GIT_OPTIONAL_LOCKS=0
series=core-m5-id
[[ $# == 1 && ( $stage == gpu || $stage == cpu ) && ${SLURM_JOB_NAME:?} == "$series-$stage" ]]
[[ ${M5_AUDIT_OK:?Check jobs, locks, non-Slurm windows, quota and allocated peak} == yes ]]
[[ ${M5_OTHER_NEW_UPPER_BYTES:?Audited upper excluding both M5 stages} =~ ^[1-9][0-9]{10,11}$ ]]
(( M5_OTHER_NEW_UPPER_BYTES >= 36000000000 && M5_OTHER_NEW_UPPER_BYTES + 4000000000 <= 300000000000 ))
[[ ${SLURM_JOB_ID:?} =~ ^[1-9][0-9]*$ && ${SLURM_RESTART_COUNT:-0} == 0 ]]
[[ ${SLURM_NNODES:?} == 1 && ${SLURM_NTASKS:?} == 1 && ${SLURM_CPUS_PER_TASK:?} == 1 ]]
[[ $(id -un) == pr0201 && $HOME == /scratch/pr0201 ]]
uid=$(id -u)
host=$(hostname -s)
[[ $uid =~ ^[1-9][0-9]*$ && $uid == "$(id -ru)" && $host != slurm-master01 ]]
[[ ${M5_REV:?Full accepted commit} =~ ^[a-f0-9]{40}$ && $(pwd -P) == "${SLURM_SUBMIT_DIR:?}" ]]
[[ $(git rev-parse --show-toplevel) == "$PWD" && $(git rev-parse HEAD) == "$M5_REV" ]]
branch=$(git branch --show-current)
dirty=$(git status --porcelain --untracked-files=all)
[[ -z $branch && -z $dirty ]]
base=$HOME/drivememdyn
R=$base/runtime
python=$R/envs/drivesuprim39/bin/python
[[ $(realpath -e "$R") == "$R" && -x $python ]]
for lock in core-b1.lock h1-spatial.lock e7-phase.lock e9-cross.lock; do
    [[ -f $R/$lock && -O $R/$lock && ! -L $R/$lock ]]
done
exec 9>>"$R/core-b1.lock"
flock -n 9
for lock in h1-spatial.lock e7-phase.lock e9-cross.lock; do
    exec {fd}<"$R/$lock"
    flock -sn "$fd"
done
prefix=$series-$stage-$SLURM_JOB_ID
log=$R/$prefix.log
shopt -s nullglob
prior=("$R/$series-$stage-"*)
[[ ${#prior[@]} == 1 && ${prior[0]} == "$log" && -f $log && ! -L $log && -O $log && ! -s $log ]]
if [[ $stage == gpu ]]; then
    [[ $host != cn18 && ${SLURM_JOB_GPUS:?} != *,* && $SLURM_JOB_GPUS != -1 ]]
    [[ ${CUDA_VISIBLE_DEVICES:?} != *,* && $CUDA_VISIBLE_DEVICES != -1 ]]
    export CUDA_CACHE_MAXSIZE=67108864
else
    [[ -z ${SLURM_JOB_GPUS:-} && ${M5_GPU_SHA256:?External GPU marker SHA} =~ ^[a-f0-9]{64}$ ]]
    [[ ${M5_GPU_RUN:?Verified GPU output} =~ ^"$R/$series-gpu-"[1-9][0-9]*\.[[:alnum:]]{8}$ ]]
    [[ $(realpath -e "$M5_GPU_RUN") == "$M5_GPU_RUN" && -O $M5_GPU_RUN && -d $M5_GPU_RUN ]]
    gpu_log=${M5_GPU_RUN%.*}.log
    [[ -f $gpu_log && ! -L $gpu_log && -O $gpu_log ]]
    grep -Fxq 'CORE M5 gpu launcher exit=0' "$gpu_log"
    grep -Fxq "GPU_VERIFIED_SHA256=$M5_GPU_SHA256" "$gpu_log"
    printf '%s  %s\n' "$M5_GPU_SHA256" "$M5_GPU_RUN/verified.json" | sha256sum -c -
    export CUDA_VISIBLE_DEVICES=''
fi

budget() {
    local usage total
    # One shared cap for the original STOP (383265) and both M5-ID stages.
    usage=$(du -sB1 -- "$R"/core-m5-*)
    total=$(awk '{s+=$1} END{printf "%.0f",s}' <<< "$usage")
    [[ $total =~ ^[0-9]+$ ]]
    echo "M5_ALLOCATED_BYTES=$total"
    # Reserve 8 MiB beyond the samples for the link and log tail.
    (( total + 8388608 <= 4000000000 ))
}
echo "CORE_REV=$M5_REV JOB=$SLURM_JOB_ID HOST=$host OTHER_UPPER_BYTES=$M5_OTHER_NEW_UPPER_BYTES"
awk -F: '/model name/{print; exit}' /proc/cpuinfo
budget
lfs quota -u "$uid" /scratch | awk '$1=="/scratch" && $2~/^[0-9]+$/ && $3~/^[0-9]+$/ && $3-$2>=4000000 {ok=1;print "FREE_KiB=" $3-$2} END{exit !ok}'
df -B1 --output=avail "$R" | awk '$1~/^[0-9]+$/ && $1>=4000000000 {ok=1;print "FREE_BYTES=" $1} END{exit !ok}'
M5_RUN=$(mktemp -d "$R/$prefix.XXXXXXXX")
cache=$(mktemp -d "$R/$prefix-cache.XXXXXXXX")
echo "RUN_DIR=$M5_RUN"
echo "CACHE_DIR=$cache"
export M5_RUN NAVSIM_DEVKIT_ROOT="$PWD" NUPLAN_MAPS_ROOT="$base/dataset/maps"
export NAVSIM_EXP_ROOT="$base/exp_v2" OPENSCENE_DATA_ROOT="$base/dataset"
unset PYTHONHOME PYTHONPATH ROBUST_HYDRA_DEBUG WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
process() {
    local label=$1 dir=$cache/$1
    shift
    mkdir -- "$dir"
    export TMPDIR="$dir" XDG_CACHE_HOME="$dir" MPLCONFIGDIR="$dir/matplotlib" TORCH_HOME="$dir/torch"
    export CUDA_CACHE_PATH="$dir/cuda" TORCH_EXTENSIONS_DIR="$dir/extensions"
    echo "PROCESS=$label"
    "$python" -Bu -m "$@" 2>&1 | tee "$cache/$label.log"
    budget
}
if [[ $stage == gpu ]]; then
    process P1 scripts.drivememdyn.m5.keys P1
    pin=$(sed -n 's/^P1_SHA256=//p' "$cache/P1.log")
    [[ $pin =~ ^[0-9a-f]{64}$ ]]
    process P2 scripts.drivememdyn.m5.keys P2 "$pin"
    final=P2
else
    process CPU scripts.drivememdyn.m5.cpu
    final=CPU
fi
digest=$(sed -n 's/^PENDING_SHA256=//p' "$cache/$final.log")
[[ $digest =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$digest" "$M5_RUN/verified.json.pending" | sha256sum -c -
sha256sum "$cache"/*.log
du -sB1 -- "$R"/core-m5-*
budget
ln -T -- "$M5_RUN/verified.json.pending" "$M5_RUN/verified.json"
echo "${stage^^}_VERIFIED_SHA256=$digest"
echo "CORE M5 ${stage^^} PASS; technical completeness only"
