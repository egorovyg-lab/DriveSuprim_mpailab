# E7.3 — remaining E5 history_5 (user submits only)

**Review/publication required. No real E7.3 inference/scoring has been run.**
Single writer scope: this directory only; E7, STATE and detached DataAstra
remain unchanged. This is offline engineering evidence, not a quality claim.

| Contract | Frozen value |
|---|---|
| Remaining | 1847 E5 centers − 12 sealed E7.2 = **1835** |
| New work | **469760** (token, absolute ID) pairs; **943190** probes |
| Reuse | original 12 remain in place, fully verified on CPU; **no recompute/copy** |
| Combined | 1847 centers, 472832 pairs, 949358 probes; linked provenance, not a new bank |
| Exclusion | all old 1180 A9.7 central IDs, disjoint from E5 |
| Selection | sorted history_5 IDs minus pilot IDs, independent of outcomes |
| GPU | one node, one A100, one CPU, 16 GiB, 2 h, no node pin |
| CPU | separate one-node job, 64 single-thread processes, 96 GiB, 6 h; four cache-build slots |
| Numerics | E7's unchanged FP32 R34 teacher, seed42, batch1, original one-stage top256 refinement |
| Scorer | existing fixed TTC adapter; baseline + forward256 + reverse256 + repeat = 514 |
| Acceptance | original finite shapes/IDs/baseline parity, repeat atol1e−8/rtol0, five safety components atol0 |
| Authorization | bank_changed / bank_authorized / query_authorized = **false** |

The accepted pilot CPU cost (~112 CPU s/episode with four processes) suggests
~54 min at ideal 64-process throughput, **not a runtime guarantee**. The 6 h
request and 96 GiB follow pinned A9 bulk, not the pilot's 40 GB memory+swap
condition. No changes to the environment, scorer, teacher or precision.

## Two explicit submissions

Submit from a clean Linux Core worktree containing the reviewed E7.3 revision.
Use the **existing clean detached** reference checkout at
`7f1d938bac8140ab028ac540ecf9c8d1157efa20`. No checkout is created by the runner.
The user already verified the pilot separately at c997eaa; its pinned marker is
`cfc1704e34c97f21d6c76a6abaec7a639b8ce0df62a36d54533b14bba6d167ad`
and manifest is
`b52e212f1172777cb0d238ee880b6e6f21a6cc09d32dc528b0b647431758c659`.

Common setup once; replace placeholders with accepted values:

```bash
export E73_REV=FULL_REVIEWED_CORE_SHA
export E7_REFERENCE=/absolute/existing/clean/detached-7f1d938
export E73_OTHER_NEW_UPPER_BYTES=AUDITED_INTEGER_BYTES
export E73_AUDIT_OK=yes
export E73_TMPFS=/dev/shm
unset E73_RUN E73_PHASE
sbatch scripts/drivememdyn/e73/run_gpu.sbatch
```

`E73_AUDIT_OK=yes` explicitly attests to **no other new-data writers** and
accounted/absent prior-node tmpfs leftovers. Re-audit before each submission.
`OTHER` includes all other new project bytes (setup/environment/other tracks,
and any unresolved prior-node temporary reserve), **excluding E6's 16 GB reserve
and runtime/e7-* (counted automatically)**. Do not copy a stale ledger number
or use zero without evidence. The runner writes/pins its per-phase ledger
automatically from this attestation and actual compute-node limits.

One GPU submission performs causal control preparation and inference.
It never reads pilot score/report files, A9.7 outcomes, trainval raw logs,
map data, or scorer outputs. The pilot manifest/control are causal/ID-only.
There is **no CPU dependency job and no automatic second submission**.

Accept `runtime/e7-launch-e73-GPU_JOB.log`, `sacct` COMPLETED/0:0, no new
unexplained warnings, `E73 GPU PASS`, cleanup residual=0, RUN_DIR,
CONTROL_SHA256, MANIFEST_SHA256 and GPU_SHA256. Then:

```bash
export E73_RUN=/scratch/pr0201/drivememdyn/runtime/e7-bulk-EXACT_SUFFIX
export E73_GPU_SHA256=EXTERNALLY_ACCEPTED_GPU_COMPLETION_SHA
sbatch scripts/drivememdyn/e73/run_cpu.sbatch
```

CPU refuses a missing/wrong externally accepted GPU SHA before new work.
It independently accepts all pilot bytes/coverage/semantics without touching
the 12 results. Keep the CPU job ID, `sacct`, bounded launcher/worker logs,
ledger, report and externally recorded VERIFIED_SHA256. Acceptance requires
1835/469760/943190, reuse12, unchanged pins and successful tmpfs cleanup.
The combined count is a provenance-linked union, not copied/reissued labels.

Read-only reconstruction (no ledger/new tmpfs; no writes within the run):

```bash
export E73_EXPECT_VERIFIED_SHA256=EXTERNALLY_RECORDED_FINAL_SHA
E73_PHASE=verify sbatch --export=ALL,E73_PHASE=verify scripts/drivememdyn/e73/run_cpu.sbatch
```

No Bash trailing-backslash continuations are needed.

## Scale, budget and failure behavior

* Global inherited `runtime/e7-phase.lock` is shared with E7. Orphan forked
  workers retain FD9, preventing another E7 phase until they exit.
* Demand queue is A9 bulk's fork-before-numerical-import pattern, not 64
  independent metadata scans. Metadata is inherited COW; cache builds/raw-log
  reads are bounded to four. Workers do not scan persistent siblings.
* E7's actual tensor/inference function is called unchanged with a delegating
  transaction observer. A9's actual score_episode/verify_score,
  production_functions and atomic transaction validators are called directly.
  No source monkeypatching, dependency copying or scorer changes.
* Admission and post-reap completion each walk global runtime/e7-* once.
  Each new attempt is accounted once at commit. During work only the bounded
  active-attempt set and phase-private tmpfs are sampled, at most every 10 s
  plus commit boundaries. **No growing persistent-tree scan per episode or
  every 250 ms**. Whole-run semantic acceptance/sealing uses a constant number
  of linear passes, not one whole-run validation per worker/result.
* Ledger target: E6 16 GB + audited OTHER + existing runtime/e7-* +
  **32 GB new persistent target** + min(tmpfs capacity, actual finite job
  memory.max + memory.swap.max) ≤ **300000000000 bytes**.
  For 96 GiB memory **and** 96 GiB swap, OTHER=33841741824 and existing=0.2 GB,
  planned aggregate is ~288.2 GB. Actual values are checked on each node.
  There is **no arbitrary 40 GB CPU-memory cap**. Unbounded cgroup limits or
  an aggregate above target STOP; do not lower safety/precision to fit.
* This is a conservative planning target and sampled guard, **not a hard
  filesystem quota**. New persistent target is empirical planning headroom,
  not the pilot's per-file-count proof. Individual files and all direct native
  worker/launcher logs have hard RLIMIT_FSIZE=64000000 B, core dumps=0.
  Slurm daemon logs go to /dev/null. A 5 GB accounting allowance covers the
  bounded 64 worker logs plus metadata. Tmpfs can spike between samples.
  Telemetry explicitly labels persistent/paired values as **upper estimates**;
  final persistent usage is measured after reap, before final service files,
  and actual final run bytes are printed after sealing.
* Private0700 tmpfs redirects HOME, TMP*, XDG and known library caches before
  heavy imports. Cleanup uses inode/device/owner/mode checks and descriptor-safe
  rmtree, **only the phase's newly created root, after children reap**.
  No deletion of old outputs/attempts, mounts, siblings, or unaccepted results.
* Four integrity boundaries: **(1)** causal/source/pilot-control and all prior
  accepted bytes before work; **(2)** source/config/loaded-module and semantic
  validation before each atomic acceptance; **(3)** input/source/map rechecks,
  all-result disk reconstruction and cleanup before final seal; **(4)** separate
  external-SHA read-only sealed verification, including full inventory and
  linked pilot semantics.
* An interrupted **unsealed** run resumes with the exact E73_RUN and same
  pinned revision; accepted episodes are verified and reused, incomplete
  attempts stay unaccepted and accounted. Re-audit OTHER/old tmpfs first.
  If interrupted during initial control/manifest publication and rejected
  as unowned, preserve the directory, account for it and start a fresh run
  only after confirming there are no accepted transactions.
  Inherited E7.2 invocation records describe computation, not publication.
  Require the phase completion marker, launcher exit and Slurm success.
  Complete GPU or sealed score rejects rerun before mutation; use verify.
  A SIGKILL/node failure may leave private tmpfs. Missing/uncertain cleanup is
  STOP until the old-node reserve is covered or release is established. The
  runner never searches other nodes or deletes old roots.

## Local checks

```bash
python3 -B scripts/drivememdyn/e73/test_e73.py -v
bash -n scripts/drivememdyn/e73/launch.sh
bash -n scripts/drivememdyn/e73/run_gpu.sbatch
bash -n scripts/drivememdyn/e73/run_cpu.sbatch
```

Tests export only pinned Git source into a temporary directory through the
existing E7 fixture helper. No installed model dependencies or real data.
They cover exact1835 partition, causal-only GPU wiring, AST3.9, >40 GB
memory+swap planning, incremental accounting, actual fork workers, 514-call
semantics, failure/reap/resume, normal entry infer→CPU→sealed verify, corruption
and no-mutation gates. These are **synthetic engineering evidence only**.
