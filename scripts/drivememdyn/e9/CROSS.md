# E9.2–3 · H1 new maps and cross-only cache

## Contract

E9.1 input contract: Core `4117bd61c2ae0f3f33ac402f38f3eb629ec54c7a`,
job `379068`, summary SHA256 `e485c334e1150b9826b815b63929e015901a5c0cff8096ad1068c6d615cfdf28`.

| Input / output | Contract |
|---|---|
| Old bank | 1180 centers; frozen `h1-spatial-367173.GG2UKmlE`, marker `701b29223e3eb3951b05487c2f16324bb42bd0459cf86127a0e622385c629d31`; read-only, no feature forward |
| New input | **All 1847** E5 `history_5` centers, all their unique 11-frame causal histories |
| Teacher / representation | Unmodified detached `7f1d938bac8140ab028ac540ecf9c8d1157efa20` replay and H1 `spatial_rows`; eval FP32 R34, seed 42, TF32 off |
| Retained maps | `arrays/features.npy`, `[N_new_frames,512,16,64]`, FP32; **all rows must remain for subsequent enlarged-bank inclusion** |
| Cross edges | Only same current command and different whole prefix; no map filter |
| Pair identity | `arrays/pairs.npy`, int64 `[P,2]`: **new center row, old center row**, sorted lexically by the two token orders; not an `i<j` symmetric bank |
| Cosines | `arrays/cosines.npy`, FP32 `[P,11]`, aligned oldest→current (−5…0 s), no shifts or time reduction |
| Deliberately absent | Old-old recomputation, new-new edges, ranks, fitted scales/weights, labels, scorer, training, query access |

H1 map channels are L2-normalized per patch with epsilon `1e-8`, then
divided by `sqrt(16*64)`. A flattened dot product is the mean of local
patch cosines. No global pooling or subsequent flattened-row normalization.
Zero patches contribute zero. This reuses the actual pinned helper, not a
replacement definition.

`stage.extraction()` cannot be reused wholesale: it hardcodes the old package,
old-old eligibility and cwd replay import. The adapter instead reuses unchanged
`replay.load_teacher`, `replay.observation`, `similarity.spatial_rows`,
`gpu_gate`, `budget`, runtime/source/photo pins and the vocabulary check.
First new-frame backbone output must equal full-teacher `patch_token` exactly.
Replay `observation` returns status `[8]`; full-teacher parity uses `[1,8]`.
Frozen shape/configuration/gradient invariants are checked explicitly.

## E9.1 integration

Sibling `preflight.prepare()` returns
`(stage, old_meta, old_arrays, new_context, summary)`.
`new_context.files/request` are **A9 runtime provenance**, while photos and
centers/frames/observations are **E5**. E5 photos are checked independently.

External `E9_PREFLIGHT` must be an absolute regular path with the externally
accepted `E9_PREFLIGHT_SHA256`. Bytes are pinned first, recomputed summary
is compared by JSON equality **before extraction**, and checked again at end.
Summary excludes job/revision and remains stable across commits when E9.1
source and inputs are unchanged.

Source checks are intentionally split: `gpu.runtime_pins(reference, context)`,
`cpu.source_pins(Core, context)`. **Never `gpu.runtime_pins(Core, ...)`**:
Core's replay differs from the accepted blob. Replay and similarity are
loaded by absolute path from the clean pinned detached reference.

## Launch: user only, after review and E9.1 acceptance

No automatic submission or next stage. Submit from the clean accepted Core
root, with `E9_REV` its full accepted SHA. The accepted E9.1 summary may have
been produced by an earlier Core commit with identical E9.1 source.

Required exported variables:

| Variable | Meaning |
|---|---|
| `E9_REV` | Full accepted clean Core revision containing E9 files |
| `E7_REFERENCE` | Absolute clean detached checkout of the reference SHA above |
| `E9_PREFLIGHT`, `E9_PREFLIGHT_SHA256` | Externally accepted E9.1 summary and hash |
| `E9_OTHER_NEW_UPPER_BYTES` | **Current audited upper bound of all other new data**, including E5, E7, prior failed E9 outputs/caches/logs, setup, and other tracks; at least 36,000,000,000 B |
| `E9_AUDIT_OK=yes` | User confirms current accounting, no concurrent writers and no unaccounted temporary data |

After setting these to accepted values, the explicit user command is:

```bash
sbatch scripts/drivememdyn/e9/run_gpu.sbatch
```

Resources: 1 node, 1 task, **1 CPU**, 1 Slurm-visible A100, 64 GiB RAM,
3 hours; `cn18` excluded, no node or physical GPU-index pin. Python 3.9:
`/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python`.
Bootstrap failures: `runtime/e9-bootstrap-JOB.log`; main log:
`runtime/e9-launch-JOB.log`. New private output
`runtime/e9-cross-JOB.XXXXXXXX`; private retained scratch
`runtime/e9-cache-JOB.XXXXXXXX`. No overwriting/resuming incomplete outputs.
On interruption preserve evidence; account those files in the next audit.

Aggregate admission is other-data upper bound + all new maps + cross arrays
+ 4 GB scratch/metadata reserve ≤ **300,000,000,000 B**. Physical disk,
soft quota (65.536 GB minimum before start), GPU and allocation RAM also gate
the run. E7/E9 advisory locks exclude cooperating writers. Owned scratch and
persistent sizes are sampled each 100 feature frames / 20 cosine blocks and at
completion; scratch >4 GB or aggregate over limit stops. This is engineering
admission/accounting, **not an OS disk quota**; noncooperating writers and
between-sample growth require the explicit audit. No shared temporary/cache
tree is used or deleted.

## Acceptance and reuse

Expected: Slurm `COMPLETED 0:0`, `E9 launcher exit=0`, printed run/cache paths,
full Core/reference SHA, `VERIFIED_SHA256`, and `E9 CROSS PASS`.
Inspect feature/cosine timings, peak allocated GPU bytes and peak RSS in
`manifest.json`/runtime files; no elapsed-time prediction is claimed.

`manifest.json` pins every accepted payload with SHA256 and size.
`verified.json` is an atomic no-clobber hard link published **last**, after
full payload verification and end-of-run input/source checks. A marker alone
is insufficient: fsync or the final quota check may still fail. Features and old inputs are never
deleted. Scratch remains outside accepted payload and must remain accounted.

Before publication and in CPU verify, independently recompute FP64 dots on
17 evenly spaced pair rows × 11 offsets from the stored maps (absolute
tolerance 2e-5). This samples numerical agreement, not all entries. Each
new frame must have at least one full-norm patch (squared norm × 1024
within 2e-5 of one); individual zero or sub-epsilon patches are allowed.
These are engineering guards, not retrieval thresholds.

Read-only CPU re-verification, with accepted Core/reference environment:

```bash
/scratch/pr0201/drivememdyn/runtime/envs/drivesuprim39/bin/python -B scripts/drivememdyn/e9/cross.py verify /scratch/pr0201/drivememdyn/runtime/e9-cross-JOB.SUFFIX --marker-sha256 ACCEPTED_E9_MARKER_SHA256
```

This command reruns E9.1 and E9 integrity checks; it does not load a teacher
or perform CUDA work. Programmatic downstream:

1. `stage.load_cache(preflight.CACHE, preflight.CACHE_SHA)` authenticates old
   metadata/features.
2. `cross.load_cache(out, accepted_e9_pin, old_meta, preflight.CACHE,
   preflight.CACHE_SHA)` authenticates E9 and returns manifest/metadata/mmaps.
3. `cross.center_inputs(meta, arrays, old_meta, new_token)` yields token-sorted
   old donor IDs, `[D,11]` visual, `[11,4]` new ego and `[D,11,4]` old ego.
   Returned arrays are copies; stored features are read-only mmaps.

**Cross data supports later CPU evaluation against the frozen old bank only.**
It is not a complete enlarged-bank LOPO cache: no new-new edges or enlarged
train-fold scales exist yet. Do not silently drop the new maps when building
that eventual bank. Current bank/query authorizations remain false.
Disjoint prefixes do not prove physical independence or causal ego origin.

## Local engineering evidence (not a real-data result)

```text
python -B scripts/drivememdyn/e9/test_cross.py -v
bash -n scripts/drivememdyn/e9/run_gpu.sbatch
```

Observed focused tests: **12/12 PASS**, CPU only. Python 3.9 AST parse and LF checks
are included; Bash syntax passed under WSL. Pinned H1 `block_plan` and
`blocked_cosines` are executed unchanged from their Git ASTs, using the
pinned `spatial_rows`, and compared to independent patch-local cosine means,
both directions and block sizes 1/4/8/64. Includes readonly mmaps, every
pair/time slot exactly once, negative eligibility/order/shape/nonfinite
inputs, zero patches, preflight SHA/equality/duplicates, budget failures,
complete production-layout retained payload, marker-last reuse and corruption.

Initial 1e-7 oracle tolerance exposed a 1.1920929e-7 FP32 reduction-order
difference on small synthetic maps; explicit engineering tolerance is 2e-7,
not a scientific similarity threshold.

No real checkpoint, E5 package, GPU extraction, Slurm environment, Python 3.9
execution, cross timing or actual cluster disk usage has been tested here.
