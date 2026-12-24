# E7.2 v2 — bounded compatibility pilot, pending Core/Critic acceptance

Only the user submits jobs. No transfer, model run, server access, A9/scorer
change, bank/query activation or automatic E7.3 is performed by this handoff.
Results are private engineering evidence, not a quality experiment.

## Frozen contract

| Item | Contract |
|---|---|
| Selection | E5 history_5; lexical first4 training_history + first8 unknown groups, earliest(timestamp_us,token) per group |
| Roles | candidate_only; bank_changed/bank_authorized/query_authorized=false |
| Exclusion | old1180 controls, checked against pinned A9.7 on CPU only |
| GPU | one Slurm-visible A100, no node pin, R34 teacher eval FP32, seed42/batch1, original one-stage top256 refinement |
| CPU | four independent single-thread OS workers, no GPU allocation, private Metric Cache from SHA-checked E5 trainval |
| Acceptance | 12 distinct groups, 3072 unique(token,absolute ID), 6168 recorded calls |
| Per episode | baseline + forward256 + reverse256 + baseline repeat; finite[256,40,3], selected/final_traj parity |
| Scoring | original raw protocol; only original TTC adapter `"5e-03"`→float0.005; repeat1e-8/rtol0; safety5 atol0 |

`prepare.sbatch` is a separate small CPU control job before GPU→CPU.
It reads A9.7 only to validate accepted ID coverage. No outcomes affect
selection or enter the GPU projection; offline_only stays CPU-only.

## Source wiring — no weakened pins

Provide `E7_REFERENCE`, an existing **clean detached checkout** of
`7f1d938bac8140ab028ac540ecf9c8d1157efa20`. No history import.
The runner calls the **real** `a9_gpu_replay.runtime_pins(reference,runtime)`
and `a9_replay.source_pins(Core,runtime)`, and additionally checks Core/ref
error_bank against the accepted package pin.
`replay_temporal` is loaded explicitly from the reference file via
`spec_from_file_location`; its SHA and `__file__` are checked. NAVSIM still
loads from Core and is checked by `loaded_sources(Core,expected)`.
The differing Core top-level TMB import is never imported as the replay helper.

Both checkouts must stay clean; Core must be the reviewed revision containing
these E7 files, not base454d258. Model/source/vocabulary/config/maps/checkpoint
and package-version pins remain unchanged. Any mismatch is STOP.

## Common disk budget (budget.py)

No system setting, mount or quota is modified. An **already existing tmpfs**
must be supplied as `E7_TMPFS`. `stat -f %T`, realpath, st_dev and statvfs
check type and capacity. Normally charge the whole mount. For shared `/dev/shm`
larger than 300 GB, charge a **40 GB planning reserve**, requiring finite
`memory.max` + `memory.swap.max` <=40 GB on the actual cgroup v2 Slurm job
ancestor, checked again for each phase. Stop on observed private usage above
the reserve. This is not a filesystem quota: job limits are not file size
limits, and samples can miss transient writes. Target <=300 GB; the operator
allows small incidental duplication overruns, not planned excess.

The coordinator creates **one new private0700 tmpfs root per phase** and passes
its path, inode/device/owner token and admitted envelope through inherited
environment only (no persistent registry). Workers check owner/device/mode
and use exactly one `worker-N` child each; the coordinator uses `coordinator`.
Workers do not create an extra phase-private tree.
All unbounded library paths are redirected **before heavy imports** into
these children: TMP/TEMP/TMPDIR, HOME, XDG cache/config/data,
Matplotlib, Torch/Inductor/extensions, Triton, HF/Transformers, CUDA, Numba,
joblib and egg caches. No persistent gpu-private/worker-private tmp trees.

Persistent writes are only the fixed source-audited A9/E7 transactions,
markers, bounded logs, locks and invocations. `MetricCacheProcessor.compute_metric_cache`
returns an object; pinned cache_smoke writes exactly one metric_cache.pkl.

| Largest phase (CPU) | Generous count including failure/pending names |
|---|---:|
| 12×(owner,adapter,export,scores,episode,calls,cache) |84 |
| accepted markers + their temporary publication names |24 |
| worker/main invocations + report/seal pending names |≤16 |
| 4 worker logs + launcher/global/per-run locks |≤11 |
| Conservative audited total |<160 files and<160 directories |
| Admission ceiling (safety margin) |512 files +512 directories |

Each process inherits **hard RLIMIT_FSIZE64,000,000B** and core dumps0.
Each file receives1MiB block/metadata allowance; each directory1MiB.
The reserved persistent phase bound is therefore:

`512 × (64,000,000 + 1,048,576) + 512 × 1,048,576 = 33,841,741,824B`.

Slurm stdout/stderr go to `/dev/null`: its separate logging daemon is NOT
controlled by the Python limit. Before admission, launcher
stdout/stderr are redirected directly to
`runtime/e7-launch-JOB_ID.log`, inheriting the hard file limit. Thus logs are
inside the finite persistent write count, not an unbounded Slurm pipe.

Include the bounded diagnostic log in setup reserves even if admission fails.
Admission before workload writes requires:

`audited other_new_upper + E6 reserve16GB + ALL pre-existing runtime/e7-* allocated-or-apparent bytes + tmpfs reserve + persistent phase bound <= 300,000,000,000B`.
The historical field `global_capacity_bound_bytes` is this planning total.

Existing attempts/retries/logs are fully counted. Each retry gets a fresh
admission; no automatic unlimited retry loop. Global inherited lock prevents
overlapping E7 phases, including orphan workers. First failed child causes
immediate termination and reaping of its siblings. Filesystem block size,
free space/inodes and soft quota headroom are checked; observed file/dir deltas
and unchanged tmpfs identity/capacity are checked at phase completion.
**Only the coordinator** does strict admission/snapshots before spawn and
after reap. Workers do not globally walk persistent outputs or enumerate
siblings' publishing score markers.

The 250ms watchdog is **telemetry**, not the proof. A tolerant sampling pass
pairs persistent usage with usage of the entire shared phase root, including
all workers. `sampled_peak_bytes=max(persistent+tmpfs per paired pass)`;
`sampled_peak_persistent_bytes` and `sampled_peak_tmpfs_bytes` are separate
maxima, not numbers added together to invent a simultaneous peak. Sampling
is sequential, not an atomic filesystem snapshot. Permission errors still
STOP; disappearing transient publication names are tolerated.
The final paired sample is after reap, before final invocation/seal service
records and before tmpfs cleanup. It preserves `final_persistent_bytes`,
`final_tmpfs_bytes`, the root path, and final sizes of all immediate private
children in `tmpfs_private_paths`; `capacity_bound` stays separate.

### Required audited ledger / conditions

Provide a SHA-pinned JSON ledger per phase (no zero-ledger example):

```json
{"schema":"e7-new-data-ledger-v1","phase":"prepare","recorded_utc":"ACTUAL_UTC","other_new_upper_bytes":AUDITED_INTEGER_BYTES,"concurrent_writers":false,"prior_tmpfs_accounted":true}
```

`AUDITED_INTEGER_BYTES` must be replaced with a measured/conservative integer.
Set phase=infer/score/verify for the respective submission. The expected SHA
is external, not inferred from arbitrary contents by the runner.
No other new-data writers may run concurrently.

On normal exit, **after all workers have been reaped**, the coordinator checks
the identity of its own newly-created root and uses descriptor-safe rmtree
only on that root. It never removes the mount, an old root or a sibling.
The bounded launcher log explicitly records
`E7 TMPFS CLEANUP PASS root=... before_bytes=... residual_bytes=0`.
Disk evidence records `cleanup={status:removed,residual_bytes:0}` while keeping
the pre-cleanup final sizes/paths. No second cleanup is performed by workers.
After final artifact publication, `E7 FINAL SIZE` also logs the persistent
run path and its measured final bytes (including its marker), plus the phase
tmpfs root and residual bytes. No new file is added inside a sealed run.

**Tmpfs may retain data after failure/SIGKILL and the next job may run on
another node.** A completed job with confirmed successful cleanup/absent root
does not require reserving the previous mount merely for this phase's data.
If cleanup is missing, uncertain, failed, or residual/late writes are observed,
reserve the previous node/mount's entire capacity in `other_new_upper_bytes`
until release is established. Failure paths retain their tree and log
RETAINED/UNCERTAIN, never claim removal. The current temporary reserve is counted once
in admission; do not omit residuals on other nodes. Slurm cleanup is not assumed.

The envelope relies on the pinned, audited dependency paths, no concurrent
project writers and no administrative mount changes. It is not a sandbox for
arbitrary malicious native code or a claim about all kernel RAM allocations.
If the node has no fitting existing tmpfs, the ledger cannot cover earlier
nodes, source audit changes, quota is insufficient, or these conditions cannot
be established: **STOP; require a suitable existing bounded filesystem/approved
isolated execution environment. Do not mount/remount or raise limits here.**

## Launch — user only, after review/publication

Prepare the explicit private empty `E7_RUN` directory and audited ledger
before submission; count this setup in the ledger/admission. All paths below
must be replaced with actual approved absolute paths and reviewed SHA values.

```bash
cd /absolute/clean/Core
export E7_REV=FULL_REVIEWED_CORE_SHA
export E7_REFERENCE=/absolute/clean/detached-7f1d938-checkout
export E7_RUN=/scratch/pr0201/drivememdyn/runtime/e7-EXPLICIT_RUN
export E7_TMPFS=/actual/existing/node/tmpfs
export E7_LEDGER=/absolute/phase-ledger.json
export E7_LEDGER_SHA256=EXPECTED_AUDITED_LEDGER_SHA
sbatch scripts/drivememdyn/e7/prepare.sbatch
```

Check `runtime/e7-launch-PREPARE_JOB.log`, CONTROL_SHA256, sacct COMPLETED/0:0.
Re-audit/update/pin the ledger for **infer**, including prior-node tmpfs:

```bash
sbatch scripts/drivememdyn/e7/run_gpu.sbatch
```

Only after GPU PASS and sacct0:0, re-audit/update/pin the ledger for **score**:

```bash
sacct -j GPU_JOB --format=JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS
sbatch scripts/drivememdyn/e7/run_cpu.sbatch
```

Retain CPU0:0, launcher log, report and externally recorded VERIFIED_SHA256.
Completed GPU is rejected **before** inference; sealed score/infer/prepare are
rejected. For unsealed interrupted GPU/CPU, the same E7_RUN reuses accepted
transactions; corrupt accepted bytes STOP before new probes/model inference.
Update/admit the retry ledger; partial attempts remain accounted and retained.

Verification requires the **external** final SHA, reconstructs the report and
checks all marker fields, artifact/directory coverage, source/adapter pins:

```bash
export E7_EXPECT_VERIFIED_SHA256=EXTERNALLY_RECORDED_FINAL_SHA
E7_PHASE=verify sbatch --export=ALL,E7_PHASE=verify scripts/drivememdyn/e7/run_cpu.sbatch
```

Use the verify ledger. No file, lock, invocation or report is written inside
the sealed run. The separate bounded launcher log is outside the seal.
Wrong/missing expected SHA, extra file/empty directory, altered fields or
changed accepted bytes STOP.

## Reuse and local evidence

`control.json` is separate from causal episodes; manifest binds helper/source/
package/selection/photo pins. Native A9 transaction schemas are unchanged and
bind the E7v2 manifest SHA. Accepted exports/scores/private cache and514 ordered
calls per episode can be consumed by E7.3 by pinned manifest/marker and
(token,absolute ID), **without recomputation**. Do not feed labels to models.

Local checks: 6 focused tests (`test_review.py`) and 10 lifecycle/contract
tests (`test_pilot.py`) passed. Tests use synthetic cache/probes and
substitute heavy operations/unavailable files; actual R34/NAVSIM, Slurm,
Python3.9 runtime, server tmpfs/quota and real package are not locally tested.
