#!/usr/bin/env python3
"""MSU270 full NAVSIM v2 R34 evaluation; invoked by msu270_navtest.sbatch.

prepare/run need the existing GPU environment; verify and helpers are stdlib-only.
No user Hydra overrides are accepted. 4GPU + sequential rank-0 CPU scoring is an
operational variant of the historical 2GPU protocol, not execution equivalence.
"""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout

from summarize_navsim_v2 import SCENES, load_tokens, summarize

ROOT = Path("/scratch/pr0201/drivememdyn")
CHECKPOINT_SHA256 = "73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21"
OLD_PREFIX = "/workspace/exp_v2/metric_cache/test/ori/"
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    # Refuse reuse of a previous run's evidence (including rank files).
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def remap_metadata(source, cache_root, expected):
    """Validate RAW rows before making a dict; never edit source metadata/cache."""
    cache_root = cache_root.resolve(strict=True)
    paths = []
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        require(header is not None and len(header) == 1 and header[0].strip(),
                "Metadata requires one nonempty header column")
        for number, row in enumerate(reader, 2):
            require(len(row) == 1 and row[0], "Malformed metadata row %d" % number)
            raw = row[0]
            require(raw.startswith(OLD_PREFIX), "Unexpected metadata prefix: " + raw)
            require(not any(c in raw for c in '\\\x00\r\n,"'),
                    "Unsafe metadata path: " + raw)
            relative = raw[len(OLD_PREFIX):]
            parts = relative.split("/")
            require(all(part not in ("", ".", "..") for part in parts),
                    "Noncanonical metadata path: " + raw)
            require(len(parts) >= 2 and parts[-1] == "metric_cache.pkl",
                    "Unexpected cache layout: " + raw)
            token = parts[-2]
            local = cache_root.joinpath(*PurePosixPath(relative).parts)
            resolved = local.resolve(strict=True)
            require(cache_root in resolved.parents and resolved.is_file(),
                    "Cache escapes root or is not a file: " + raw)
            paths.append((token, str(local)))
    counts = Counter(token for token, _ in paths)
    duplicates = sorted(token for token, count in counts.items() if count != 1)
    missing, extra = expected - counts.keys(), counts.keys() - expected
    require(not duplicates and not missing and not extra and len(paths) == len(expected),
            "Metadata coverage: rows=%d duplicate=%s missing=%s extra=%s" %
            (len(paths), duplicates[:5], sorted(missing)[:5], sorted(extra)[:5]))
    return header[0], dict(paths)


def overrides(run):
    """Bounded argv: full tokens stay in navtest.yaml, NOT a >128KiB argv item."""
    return [
        "+debug=false", "+use_pdm_closed=false", "++trainer.params.devices=4",
        "trainer.params.num_nodes=1", "trainer.params.accelerator=gpu",
        "trainer.params.strategy=ddp", "trainer.params.precision=32",
        "trainer.params.fast_dev_run=false",
        "agent=drivesuprim_agent_r34", "train_test_split=navtest", "worker=sequential",
        "train_test_split.scene_filter.max_scenes=null",
        "dataloader.params.batch_size=1", "dataloader.params.num_workers=4",
        "agent.checkpoint_path=" + str(ROOT / "exp_v2/model_ckpt/drivesuprim_r34.ckpt"),
        "agent.config.training=false", "agent.config.only_ori_input=true",
        "agent.config.inference.model=teacher", "agent.config.inference.save_pickle=false",
        "agent.config.refinement.use_multi_stage=true",
        "agent.config.refinement.num_refinement_stage=1",
        "agent.config.refinement.stage_layers=3", "agent.config.refinement.topks=256",
        "experiment_name=r34-full-navtest-gpu4", "output_dir=" + str(run / "output"),
        "+cache_path=null", "metric_cache_path=" + str(run / "metric-cache"),
        "scorer.config.human_penalty_filter=true",
        "scorer.config.lane_keeping_weight=2.0", "scorer.config.history_comfort_weight=2.0",
        "scorer.config.two_frame_extended_comfort_weight=2.0",
        "scorer.config.progress_weight=5.0", "scorer.config.ttc_weight=5.0",
    ]


def git(code, *args):
    return subprocess.check_output(["git", "-C", str(code), *args], text=True).strip()


def check_frozen(run, code):
    provenance = read_json(run / "provenance.json")
    require(git(code, "rev-parse", "HEAD") == provenance["revision"], "Code revision changed")
    require(not git(code, "status", "--porcelain", "--untracked-files=all"), "Code is dirty")
    for path, digest in provenance["frozen_sha256"].items():
        require(sha(Path(path)) == digest, "Frozen input changed: " + path)
    require(read_json(run / "overrides.json") == overrides(run), "Partial/modified config")
    require(load_tokens(run / "tokens.txt") == load_tokens(
        code / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"),
        "Manifest is not full navtest")
    return provenance


def prepare(run, code):
    # Cheap gates first, GPU imports/model allocation only after metadata validation.
    require(git(code, "branch", "--show-current") in ("", "DriveMemDyn"),
            "Require detached pinned source or DriveMemDyn branch")
    require(not git(code, "status", "--porcelain", "--untracked-files=all"), "Code is dirty")
    revision = git(code, "rev-parse", "HEAD")
    require(revision == os.environ["MSU270_NAVTEST_REVISION"], "Revision changed")
    common = code / "navsim/planning/script/config/common"
    split = common / "train_test_split/scene_filter/navtest.yaml"
    expected = load_tokens(split)
    cache_root = ROOT / "exp_v2/metric_cache/test/ori"
    source = cache_root / "metadata/ori_metadata_node_0.csv"
    header, mapping = remap_metadata(source, cache_root, expected)
    checkpoint = ROOT / "exp_v2/model_ckpt/drivesuprim_r34.ckpt"
    require(sha(checkpoint) == CHECKPOINT_SHA256, "Checkpoint SHA256 mismatch")
    data_paths = dict(logs=str(ROOT / "dataset/navsim_logs/test"),
                      sensors=str(ROOT / "dataset/sensor_blobs/test"),
                      maps=str(ROOT / "dataset/maps"), cache=str(cache_root),
                      checkpoint=str(checkpoint))
    for key in ("logs", "sensors", "maps", "cache"):
        require(Path(data_paths[key]).is_dir(), "Missing data directory: " + data_paths[key])
    vocab = code / "traj_final/test_8192_kmeans.npy"
    require(vocab.is_file(), "Missing trajectory vocabulary")

    with (run / "tokens.txt").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(sorted(expected)) + "\n")
    with (run / "manifest.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["token", "cache_path"])
        writer.writerows((token, mapping[token]) for token in sorted(expected))
    metadata = run / "metric-cache/metadata/local.csv"
    metadata.parent.mkdir(parents=True)
    with metadata.open("x", encoding="utf-8") as stream:
        stream.write(header + "\n" + "\n".join(mapping[token] for token in sorted(expected)) + "\n")
    save(run / "overrides.json", overrides(run))

    import torch
    import pytorch_lightning as pl
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataloader import MetricCacheLoader

    require(sys.version_info[:2] == (3, 9), "Require Python 3.9 runtime")
    require(torch.__version__ == "2.0.1+cu118" and pl.__version__ == "2.2.1",
            "Unexpected torch/Lightning version")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 4, "Require 4 visible GPUs")
    pl.seed_everything(SEED, workers=True)
    cfg = OmegaConf.load(split)
    require(set(cfg.tokens) == expected and len(cfg.tokens) == SCENES and cfg.max_scenes is None,
            "Partial navtest scene filter")
    require(not getattr(cfg, "include_synthetic_scenes", False), "Synthetic scenes not allowed")
    for name in cfg.log_names:
        require((Path(data_paths["logs"]) / (name + ".pkl")).is_file(), "Missing navtest log: " + name)
    require(set(MetricCacheLoader(run / "metric-cache").tokens) == expected,
            "Run-local metadata loader coverage mismatch")
    agent_cfg = OmegaConf.load(common / "agent/drivesuprim_agent_r34.yaml")
    agent_cfg.checkpoint_path = str(checkpoint)
    agent_cfg.config.training = False
    agent_cfg.config.only_ori_input = True
    agent_cfg.config.inference.model = "teacher"
    agent_cfg.config.refinement.use_multi_stage = True
    agent_cfg.config.refinement.num_refinement_stage = 1
    agent_cfg.config.refinement.stage_layers = "3"
    agent_cfg.config.refinement.topks = "256"
    agent = instantiate(agent_cfg)
    weights = torch.load(checkpoint, map_location="cpu")["state_dict"]
    compatibility = agent.load_state_dict(
        {key.replace("agent.", ""): value for key, value in weights.items()}, strict=False)
    save(run / "checkpoint-keys.json", dict(missing=compatibility.missing_keys,
                                          unexpected=compatibility.unexpected_keys))
    require(not compatibility.missing_keys and not compatibility.unexpected_keys,
            "Checkpoint key incompatibility")
    frozen = [split, source, vocab, run / "tokens.txt", run / "manifest.csv", metadata,
              run / "overrides.json", run / "checkpoint-keys.json"]
    save(run / "provenance.json", dict(
        revision=revision, git_status="", seed=SEED, scenes=SCENES,
        checkpoint_sha256=CHECKPOINT_SHA256, data_paths=data_paths,
        frozen_sha256={str(path): sha(path) for path in frozen},
        python=sys.version, executable=sys.executable, torch=torch.__version__,
        lightning=pl.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"),
        worker="sequential", devices=4, precision=32, dataloader_workers_per_rank=4,
        protocol="R34 teacher refinement1/3/256; 4GPU/sequential != historical 2GPU execution",
        metadata_scope="raw exact token coverage and local file existence; no full cache deserialization"))
    for path in (run / "tokens.txt", run / "manifest.csv", metadata, run / "overrides.json"):
        path.chmod(0o444)
    print("FULL NAVTEST FROZEN: %d scenes; CHECKPOINT KEYS OK" % SCENES, flush=True)


def lightning_hydra_overrides(run, local_rank):
    """Exact suffix appended by Lightning 2.2.1 _hydra_subprocess_cmd."""
    require(local_rank in ("1", "2", "3"), "Invalid child LOCAL_RANK")
    return [
        'hydra.run.dir="%s"' % (run / "output"),
        "hydra.job.name=train_ddp_process_" + local_rank,
        "hydra.output_subdir=null",
    ]


def run_evaluation(run, code, hydra_overrides=()):
    check_frozen(run, code)
    import torch
    import torch.distributed as dist
    import pytorch_lightning as pl
    from navsim.planning.script.run_pdm_score_one_stage_gpu_ssl import main

    pl.seed_everything(SEED, workers=True)
    # Keep Lightning's validated per-child Hydra settings: in particular, children
    # must not concurrently rewrite rank0's saved Hydra config.
    sys.argv[1:] = read_json(run / "overrides.json") + list(hydra_overrides)
    main()
    require(dist.is_initialized() and dist.get_world_size() == 4, "Require DDP world_size=4")
    rank = dist.get_rank()
    save(run / ("rank-%d.json" % rank), dict(
        rank=rank, local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        world_size=dist.get_world_size(), device=torch.cuda.current_device(),
        seed=SEED, main_returned=True, host=platform.node(), job=os.environ.get("SLURM_JOB_ID"),
        revision=os.environ["MSU270_NAVTEST_REVISION"],
        manifest_sha256=sha(run / "manifest.csv"), overrides_sha256=sha(run / "overrides.json")))


def validate_ranks(run):
    require({path.name for path in run.glob("rank-*.json")}
            == {"rank-%d.json" % rank for rank in range(4)}, "Require exactly four rank records")
    records = []
    for rank in range(4):
        record = read_json(run / ("rank-%d.json" % rank))
        require(all(type(record.get(key)) is int for key in ("rank", "world_size", "device", "local_rank", "seed")),
                "Missing/noninteger rank evidence")
        require(record["rank"] == record["local_rank"] == record["device"] == rank
                and record["world_size"] == 4 and record["seed"] == SEED
                and record.get("main_returned") is True, "Invalid rank/device/world_size/seed evidence")
        records.append(record)
    for key in ("host", "job", "revision", "manifest_sha256", "overrides_sha256"):
        require(all(record.get(key) and record[key] == records[0].get(key) for record in records),
                "Missing/inconsistent rank evidence: " + key)
    require(records[0]["manifest_sha256"] == sha(run / "manifest.csv")
            and records[0]["overrides_sha256"] == sha(run / "overrides.json"),
            "Rank evidence refers to different inputs")
    return records


def validate_comfort(csv_path):
    """Require a positive COUNT of available finite scores, not positive values.

    Zero comfort is valid. NaN for no neighbor is allowed. No independent pair
    oracle is claimed: the core CSV omits log/time; do not deserialize 12146
    caches a second time merely to enumerate pairs.
    """
    available = []
    missing = 0
    summary = None
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require("two_frame_extended_comfort" in (reader.fieldnames or []), "Missing comfort column")
        for row in reader:
            raw = row["two_frame_extended_comfort"]
            require(raw is not None, "Missing comfort cell")
            value = float(raw) if raw.strip() else float("nan")
            if row["token"] == "average_all_frames":
                summary = value
            elif math.isnan(value):
                missing += 1
            else:
                require(math.isfinite(value) and 0 <= value <= 1, "Invalid available comfort")
                available.append(value)
    require(available, "No available finite two-frame comfort")
    require(summary is not None and math.isfinite(summary)
            and math.isclose(summary, math.fsum(available) / len(available), rel_tol=0, abs_tol=1e-10),
            "Comfort summary disagrees with available scene mean")
    return dict(available=len(available), no_neighbor_nan=missing)


def verify(run, code):
    provenance = check_frozen(run, code)
    ranks = validate_ranks(run)
    require(ranks[0]["revision"] == provenance["revision"]
            and ranks[0]["job"] == provenance["job"] and ranks[0]["host"] == provenance["host"],
            "Rank evidence disagrees with provenance")
    files = list((run / "output").glob("*.csv"))
    require(len(files) == 1, "Require exactly one output CSV")
    csv_path = files[0]
    captured = io.StringIO()
    with redirect_stdout(captured):
        summarize(csv_path, run / "tokens.txt")
    text = captured.getvalue()
    print(text, end="", flush=True)
    with (run / "summary.txt").open("x", encoding="utf-8") as stream:
        stream.write(text)
    comfort = validate_comfort(csv_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        scores = [float(row["score"]) for row in csv.DictReader(stream)
                  if row["token"] != "average_all_frames"]
    result = dict(accepted=True, scenes=SCENES, valid=SCENES,
                  mean_score=math.fsum(scores) / len(scores),
                  csv=str(csv_path), csv_sha256=sha(csv_path), comfort=comfort,
                  revision=provenance["revision"], seed=SEED, ranks=4,
                  scope=provenance["protocol"], summary_validator="summarize_navsim_v2.py")
    save(run / "acceptance.json", result)
    print(json.dumps(result, indent=2), flush=True)
    print("FULL NAVTEST ACCEPTED", flush=True)


def main():
    run = Path(os.environ["MSU270_NAVTEST_RUN"]).resolve(strict=True)
    code = Path(os.environ["NAVSIM_DEVKIT_ROOT"]).resolve(strict=True)
    args = sys.argv[1:]
    if args == ["prepare"]:
        prepare(run, code)
    elif args == ["verify"]:
        verify(run, code)
    elif args == ["run"] or ("LOCAL_RANK" in os.environ and args == overrides(run)):
        # PL re-execs this file with the Hydra argv set by run_evaluation().
        run_evaluation(run, code)
    elif "LOCAL_RANK" in os.environ and args == overrides(run) + lightning_hydra_overrides(
            run, os.environ["LOCAL_RANK"]):
        run_evaluation(run, code, args[-3:])
    else:
        raise ValueError("Use prepare/run/verify via msu270_navtest.sbatch; no custom overrides")


if __name__ == "__main__":
    main()
