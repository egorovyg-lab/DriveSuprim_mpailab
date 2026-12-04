#!/usr/bin/env bash
# Astra host Bash, from the directory containing this reviewed standalone file:
#   bash run_stock_drsu_smoke.sh --gpu HOST_NVIDIA_SMI_INDEX \
#     --approved-train-plan-sha256 TRUSTED_SHA256 --trust-installed-inputs
# Obtain TRUSTED_SHA256 from an independently approved TRAIN plan or receipt
# that binds the intended teacher identity, log root and camera root. Do not
# derive it from the live plan or from that plan's own inputs section.
# Trust flag: operator attests the configured, immutable installed OpenScene logs,
# camera blobs, stock checkpoint and vocabulary are trusted. Pickle is executable.
# No delivery/sync, scoring, cached features, replay arrays or automatic retry.
# Keep /tmp/drex-stock-drsu-gpu.* (inside egorov_drivesuprim) local and private.
# 6144 MiB is a free-memory admission threshold, not a measured model peak.
set +x
set -euo pipefail
umask 077
if [[ $# != 5 || $1 != --gpu || ! $2 =~ ^(0|[1-9][0-9]{0,2})$ ||
      $3 != --approved-train-plan-sha256 || ! $4 =~ ^[0-9a-f]{64}$ || $5 != --trust-installed-inputs ]]; then
  printf '%s\n' 'incomplete: requires --gpu HOST_NVIDIA_SMI_INDEX --approved-train-plan-sha256 TRUSTED_SHA256 --trust-installed-inputs' >&2
  exit 2
fi
gpu_index=$2
approved_train_plan_sha256=$4
min_free_mib=6144

run_attempt() {
  local launcher_sha row uuid host_free_mib
  local pattern='^[[:blank:]]*([0-9]{1,3})[[:blank:]]*,[[:blank:]]*(GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})[[:blank:]]*,[[:blank:]]*([0-9]{1,8})[[:blank:]]*$'
  if ! row=$(timeout --signal=KILL 5s nvidia-smi -i "$gpu_index" \
      --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits) ||
      [[ ! $row =~ $pattern ]] || [[ ${BASH_REMATCH[1]} != "$gpu_index" ]]; then
    printf '{"status":"incomplete","first_failure":"host GPU identity or memory unavailable","min_free_mib":%s,"host_free_mib":null}\n' "$min_free_mib"
    return 2
  fi
  uuid=${BASH_REMATCH[2]}
  host_free_mib=$((10#${BASH_REMATCH[3]}))
  if (( host_free_mib < min_free_mib )); then
    printf '{"status":"incomplete","first_failure":"insufficient host GPU free memory","min_free_mib":%s,"host_free_mib":%s}\n' \
      "$min_free_mib" "$host_free_mib"
    return 2
  fi
  launcher_sha=$(sha256sum < "$launcher") || return 20
  docker exec -i -e "CUDA_VISIBLE_DEVICES=$uuid" -e "DRSU_GPU_MIN_FREE_MIB=$min_free_mib" \
    -e "DRSU_APPROVED_TRAIN_PLAN_SHA256=$approved_train_plan_sha256" \
    -w /workspace/DriveSuprim egorov_drivesuprim bash -ec '
    printf -v now "%(%s)T" -1
    remaining=$(( $1 - now - 5 ))
    (( remaining > 0 && remaining <= 175 )) || exit 124
    exec timeout --signal=KILL "${remaining}s" bash -c "$2" _ "$3" "$4" "$5" "$6"
  ' _ "$deadline" '
    set -euo pipefail
    umask 077
    export GIT_OPTIONAL_LOCKS=0
    check_checkout() {
      local head dirty
      [[ $(pwd -P) == /workspace/DriveSuprim ]] || return 1
      head=$(git rev-parse HEAD) || return 1
      dirty=$(git -c core.fsmonitor=false status --porcelain --untracked-files=all -- navsim) || return 1
      [[ $head == "$1" && -z $dirty ]]
    }
    check_checkout "$1" >/dev/null 2>&1 || exit 20
    out=$(mktemp -d /tmp/drex-stock-drsu-gpu.XXXXXXXX) || exit 21
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    export BLIS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 ROBUST_HYDRA_DEBUG=false
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/matplotlib" TMPDIR="$out"
    cat > "$out/runner.py" || exit 21
    rc=0
    /opt/conda/envs/drivesuprim/bin/python -IB -X pycache_prefix=/dev/null \
      "$out/runner.py" "$out" "$1" "$2" "$3" "$4" > "$out/runtime.log" 2>&1 || rc=$?
    if [[ ($rc == 0 || $rc == 2) && -s "$out/aggregate.json" ]]; then
      cat "$out/aggregate.json"
      exit "$rc"
    fi
    exit 22
  ' 4fc61b827b73d47058980774aa800ed084ed4f81 "${launcher_sha%% *}" "$gpu_index" "$host_free_mib" <<'PY'
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import random
import re
import stat
import sys
from time import monotonic, process_time
from types import SimpleNamespace

TASK = "drexdrive-cross-traffic/stock-drsu-replay-v0"
REPO = Path("/workspace/DriveSuprim")
EXP = Path("/workspace/exp_v2")
PLAN = EXP / "drivemem_memory/selector_data_expansion_v2/acquisition_plan.json"
REQUEST = EXP / "drex_rollout_audit/rollout_audit_pool64_v1/audit_request.json"
REQUEST_SHA = "b987ad5b8219605d64f25e674a1b3b0fb13a55a53ada1d3c3f1ef339650c72e1"
PREFIX = b"drexdrive-cross-traffic/binding-smoke-v0:"
HEX = re.compile(r"[0-9a-f]{64}")
SEGMENT = re.compile(r"(.+_veh-[^_]+)_\d+_\d+")
MIB = 1 << 20
MIN_FREE_MIB = int(os.environ["DRSU_GPU_MIN_FREE_MIB"])
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SEED = 0
N_SEGMENTS = 22
HISTORY_KEYS = ("ego2global_translation", "ego2global_rotation", "ego_dynamic_state", "driving_command")
OUT = Path(sys.argv[1])


class GateError(ValueError):
    """Only fixed, non-private reasons are allowed."""


def require(ok, reason="gate condition failed"):
    if not ok:
        raise GateError(reason)


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def checked_file(path: Path, limit: int):
    require(path.is_absolute() and path.resolve(strict=True) == path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit)
        yield stream, info
        require(stamp(info) == stamp(os.fstat(stream.fileno())), "input changed while open")


def digest(stream, size, end=None):
    result = sha256()
    remaining = size
    while remaining:
        require(end is None or monotonic() < end, "session input time cap")
        block = stream.read(min(4 * MIB, remaining))
        require(block)
        result.update(block)
        remaining -= len(block)
    require(not stream.read(1))
    stream.seek(0)
    return result.hexdigest()


def unique_json(pairs):
    doc = dict(pairs)
    require(len(doc) == len(pairs), "duplicate JSON key")
    return doc


def document(path, limit, pin=None):
    with checked_file(path, limit) as (stream, info):
        blob = stream.read(info.st_size + 1)
        require(len(blob) == info.st_size)
    actual = sha256(blob).hexdigest()
    require(pin is None or actual == pin, "metadata SHA mismatch")
    obj = json.loads(blob, object_pairs_hook=unique_json)
    require(type(obj) is dict)
    return obj, actual


def directory(value):
    path = Path(value)
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir())
    return path


def write_json(name, data):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def frozen_scene():
    request, _ = document(REQUEST, 128 * MIB, REQUEST_SHA)
    scenes = {}
    for row in request["records"]:
        token, session = row["token"], row["session_id"]
        require(re.fullmatch(r"[a-f0-9]{16}", token) and token not in scenes)
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", session))
        scenes[token] = session
    require(len(scenes) == 651 and len(set(scenes.values())) == 32)
    token = min(scenes, key=lambda t: (sha256(PREFIX + t.encode("ascii")).digest(), t))
    return token, scenes[token]


def session_history(logs, session, token, history_count, pins):
    # Match the operator's 22-segment probe and drivemem.session_id. Do not use
    # SceneLoader: it can overwrite duplicate tokens and accesses future fields.
    end = monotonic() + 55
    paths = []
    with os.scandir(logs) as entries:
        for i, entry in enumerate(entries):
            require(i < 100_000 and monotonic() < end, "session directory scan cap")
            if not entry.name.endswith(".pkl"):
                continue
            match = SEGMENT.fullmatch(entry.name[:-4])
            if match and match[1] == session:
                require(entry.is_file(follow_symlinks=False), "nonregular matching segment")
                paths.append(logs / entry.name)
    require(len(paths) == N_SEGMENTS, "expected exactly 22 matching segments")
    provenance, seen_files, total, found = [], set(), 0, None
    for path in sorted(paths):
        require(monotonic() < end, "session input time cap")
        with checked_file(path, 128 * MIB) as (stream, info):
            inode = (info.st_dev, info.st_ino)
            total += info.st_size
            require(total <= 1024 * MIB and inode not in seen_files, "session bytes cap or aliased segment")
            seen_files.add(inode)
            # Hash and deserialize the same bounded bytes. Only installed
            # trusted segments of this TRAIN session reach pickle.loads.
            blob = stream.read(info.st_size + 1)
            require(len(blob) == info.st_size)
            actual = sha256(blob).hexdigest()
            pinned = str(path) in pins
            require(not pinned or actual == pins[str(path)], "pinned session log SHA mismatch")
            provenance.append(dict(path=str(path), sha256=actual, bytes=info.st_size, acquisition_pinned=pinned))
            frames = pickle.loads(blob)
            del blob
        require(type(frames) is list and 0 < len(frames) <= 100_000)
        for i, frame in enumerate(frames):
            require(monotonic() < end, "session input time cap")
            if frame["token"] == token:
                require(found is None, "original scene token duplicated")
                require(i + 1 >= history_count, "insufficient within-segment history")
                found = (path.stem, i, frames[i + 1 - history_count:i + 1])
        del frames, frame
    require(found is not None, "original scene token not found")
    log_name, position, history = found
    require(all(frame["log_name"] == log_name for frame in history), "history log mismatch")
    stamps = [frame["timestamp"] for frame in history]
    require(all(type(t) is int or getattr(getattr(t, "dtype", None), "kind", None) in ("i", "u")
                for t in stamps), "invalid history timestamps")
    stamps = list(map(int, stamps))
    require(all(a < b for a, b in zip(stamps, stamps[1:])), "history timestamps not strictly ordered")
    return log_name, position, history, stamps, provenance


def verified_sources(source_pins):
    require(type(source_pins) is dict and 0 < len(source_pins) <= 100)
    for name, pin in sorted(source_pins.items()):
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and rel.parts[0] == "navsim")
        require(HEX.fullmatch(pin))
        with checked_file(REPO / rel, 8 * MIB) as (stream, info):
            require(digest(stream, info.st_size) == pin, "source SHA mismatch")


def causal_frames(history, sensors, sensor_config, log_name, opened):
    projected, images, total = [], [], 0
    for index, frame in enumerate(history):
        names = sensor_config.get_sensors_at_iteration(index)
        require("lidar_pc" not in names and 0 < len(names) <= 8)
        cam_dict, used = {}, set()
        for name, spec in frame["cams"].items():
            lower = name.lower()
            if lower not in names:
                continue
            require(lower not in used, "duplicate history camera")
            used.add(lower)
            value = spec["data_path"]
            path = Path(value)
            require(not path.is_absolute() and len(path.parts) >= 2 and path.parts[0] == log_name
                    and ".." not in path.parts and "\\" not in value
                    and path.suffix.lower() in (".jpg", ".jpeg", ".png"), "unexpected history camera path")
            stream, info = opened.enter_context(checked_file(sensors / path, 16 * MIB))
            total += info.st_size
            require(total <= 256 * MIB, "history camera bytes cap")
            images.append(dict(history_index=index, camera=lower, path=str(path),
                               bytes=info.st_size, sha256=digest(stream, info.st_size)))
            cam_dict[name] = {key: spec[key] for key in
                              ("sensor2lidar_rotation", "sensor2lidar_translation", "cam_intrinsic", "distortion")}
            # Have the stock camera loader read the already checked inode.
            cam_dict[name]["data_path"] = "/proc/self/fd/" + str(stream.fileno())
        require(used == set(names), "missing history camera")
        projected.append(dict({key: frame[key] for key in HISTORY_KEYS}, cams=cam_dict, lidar_path=None))
    return projected, images


def main():
    start, cpu = monotonic(), process_time()
    stage = "pinned runtime"
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    memory = dict(min_free_mib=MIN_FREE_MIB, host_free_mib=int(sys.argv[5]),
                  torch_free_mib_before_probe=None, torch_free_mib_before_transfer=None)
    cuda = dict(host_index=int(sys.argv[4]), uuid=gpu_uuid, device="cuda:0", memory=memory)
    private = dict(task=TASK, status="incomplete", revision=sys.argv[2], launcher_sha256=sys.argv[3])
    private["cuda"] = cuda
    try:
        require(sys.version_info[:3] == (3, 9, 23) and GPU_UUID.fullmatch(gpu_uuid)
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8")
        with checked_file(Path(__file__), MIB) as (stream, info):
            private["runner_sha256"] = digest(stream, info.st_size)

        stage = "single visible CUDA device"
        import torch

        require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                "expected exactly one visible CUDA device")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

        def gpu_memory(when):
            free, total = torch.cuda.mem_get_info(device)
            require(type(free) is int and type(total) is int and 0 <= free <= total and total > 0,
                    "invalid CUDA memory reading")
            cuda[f"memory_{when}_bytes"] = dict(free=free, total=total)
            memory[f"torch_free_mib_{when}"] = free // MIB
            require(free >= MIN_FREE_MIB * MIB, "insufficient CUDA free memory")

        stage = "CUDA memory before first kernel"
        gpu_memory("before_probe")
        stage = "CUDA deterministic policy and first kernel"
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.random.default_generator.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        props = torch.cuda.get_device_properties(device)
        cuda.update(torch_build_cuda=torch.version.cuda, name=props.name,
                    compute_capability=[props.major, props.minor],
                    cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
        probe_start = monotonic()
        with torch.no_grad():
            probe = torch.ones((2, 2), dtype=torch.float32, device=device)
            product = probe @ probe
            torch.cuda.synchronize(device)
            require(product[0, 0].item() == 2.0, "unexpected CUDA probe result")
        del probe, product
        cuda["kernel_probe_wall_s"] = monotonic() - probe_start

        stage = "pinned TRAIN request"
        token, session = frozen_scene()
        private["scene"] = dict(split="archived TRAIN diagnostic", request_sha256=REQUEST_SHA,
                                request_path=str(REQUEST), token=token, session_id=session)

        stage = "independently approved TRAIN acquisition/source identity link"
        approved_plan = os.environ.get("DRSU_APPROVED_TRAIN_PLAN_SHA256", "")
        require(HEX.fullmatch(approved_plan), "approved TRAIN plan SHA is required")
        plan, plan_sha = document(PLAN, 16 * MIB, approved_plan)
        src = directory(plan["options"]["source"]) / "identity.json"
        require(EXP in src.parents)
        pins = plan["inputs"]
        pin = pins[str(src)]
        require(HEX.fullmatch(pin))
        identity, _ = document(src, 4 * MIB, pin)
        private["identity"] = dict(plan=str(PLAN), plan_sha256=plan_sha, approved_train_plan_sha256=approved_plan,
                                   source=str(src), source_sha256=pin)

        stage = "stock eval teacher config"
        spec = identity["agent"]
        cfg = spec["config"]
        infer, refine = cfg["inference"], cfg["refinement"]
        history_count = identity["train_test_split"]["scene_filter"]["num_history_frames"]
        checkpoint = Path(spec["checkpoint_path"])
        checkpoint_pin = identity["checkpoint_sha256"]
        require(spec["_target_"] == "navsim.agents.drivesuprim.drivesuprim_agent.DriveSuprimAgent"
                and cfg["training"] is False and infer["model"] == "teacher"
                and not infer.get("save_pickle", False)
                and refine["use_multi_stage"] is True and infer["use_first_stage_traj_in_infer"] is False
                and infer.get("protocol", "navsim_v2") in ("navsim_v1", "navsim_v2")
                and HEX.fullmatch(checkpoint_pin))
        # These stock constructors use no extra backbone checkpoint/download.
        require(cfg.get("backbone_type", "resnet34") in ("resnet34", "resnet50"),
                "backbone is outside the verified single-checkpoint route")
        require(type(history_count) is int and history_count == 4)
        require("${" not in json.dumps(spec), "agent configuration was not resolved at source")
        targets = {
            "navsim.agents.drivesuprim.drivesuprim_agent.DriveSuprimAgent",
            "navsim.agents.drivesuprim.drivesuprim_config.DriveSuprimConfig",
            "navsim.agents.drivesuprim.drivesuprim_config.EgoPerturbConfig",
            "navsim.agents.drivesuprim.drivesuprim_config.RefinementConfig",
            "navsim.agents.drivesuprim.drivesuprim_config.InferConfig",
            "nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling",
        }

        def verify_targets(node):
            if type(node) is dict:
                require("_target_" not in node or node["_target_"] in targets)
                for item in node.values():
                    verify_targets(item)
            elif type(node) is list:
                for item in node:
                    verify_targets(item)

        verify_targets(spec)
        private["agent_config"] = spec
        stage = "teacher source SHA checks"
        verified_sources(identity["sources"])
        private["source_sha256"] = identity["sources"]

        stage = "configured installed trainval roots"
        logs, sensors = (directory(identity[key]) for key in ("navsim_log_path", "original_sensor_path"))
        private["installed_inputs"] = dict(logs=str(logs), sensors=str(sensors), operator_trusted=True)
        stage = "original session membership and history"
        log_name, position, history, timestamps, logs_provenance = session_history(
            logs, session, token, history_count, pins)
        private["scene"].update(log=log_name, initial_frame_index=position, initial_timestamp_us=timestamps[-1],
                                history_tokens=[frame["token"] for frame in history],
                                history_timestamps_us=timestamps)
        private["log_segments"] = logs_provenance

        stage = "stock runtime imports and preprocessing policy"
        sys.path.insert(0, str(REPO))
        import cv2
        import numpy as np
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from torch.utils.data import default_collate
        from navsim.agents.drivesuprim.drivesuprim_features import DriveSuprimFeatureBuilder
        from navsim.planning.training.dataset_ssl import DatasetSSL

        cv2.setNumThreads(2)
        cv2.ocl.setUseOpenCL(False)
        random.seed(SEED)
        np.random.seed(SEED)
        private["runtime"] = dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__,
                                  opencv=cv2.__version__, seed=SEED, device=str(device), threads=2, interop_threads=1,
                                  deterministic_algorithms=True, cudnn_benchmark=False, tf32=False)
        # Check the model asset SHA before any checkpoint deserialization.
        stage = "checkpoint SHA verification"
        with ExitStack() as assets:
            checkpoint_file, ck_info = assets.enter_context(checked_file(checkpoint, 4 * 1024 * MIB))
            require(digest(checkpoint_file, ck_info.st_size) == checkpoint_pin, "checkpoint SHA mismatch")
            private["checkpoint"] = dict(path=str(checkpoint), sha256=checkpoint_pin, bytes=ck_info.st_size)
            stage = "configured model vocabulary"
            vocab_path = Path(cfg["vocab_path"])
            require(REPO in vocab_path.parents or EXP in vocab_path.parents)
            require(vocab_path.suffix == ".npy")
            vocab_file, v_info = assets.enter_context(checked_file(vocab_path, 64 * MIB))
            private["construction_vocab"] = dict(path=str(vocab_path), bytes=v_info.st_size,
                                                 sha256=digest(vocab_file, v_info.st_size))
            stage = "stock agent construction"
            model_cfg = OmegaConf.create(spec)
            model_cfg.checkpoint_path = f"/proc/self/fd/{checkpoint_file.fileno()}"
            model_cfg.config.vocab_path = f"/proc/self/fd/{vocab_file.fileno()}"
            agent = instantiate(model_cfg)
            config = agent._config
            require(config.training is False and config.inference.model == "teacher")
            klist = [int(x) for x in str(config.refinement.topks).split("+")]
            n_vocab = config.vocab_size
            require(len(klist) == config.refinement.num_refinement_stage
                    and all(0 < k <= n_vocab for k in klist))
            count, horizon = klist[-1], config.trajectory_sampling.num_poses
            require(horizon == 40 and config.trajectory_sampling.time_horizon == 4.0
                    and config.trajectory_sampling.interval_length == 0.1)

            stage = "history-only camera and feature input"
            sensor_config = agent.get_sensor_config()
            with ExitStack() as cameras:
                frames, images = causal_frames(history, sensors, sensor_config, log_name, cameras)
                del history
                loader = SimpleNamespace(tokens=[token], scene_frames_dicts={token: frames},
                                         _sensor_blobs_path=sensors, _sensor_config=sensor_config,
                                         _scene_filter=SimpleNamespace(num_history_frames=history_count))
                builders = agent.get_feature_builders()
                require(len(builders) == 1 and type(builders[0]) is DriveSuprimFeatureBuilder)
                # DatasetSSL's AgentInput-only branch calls a one-arg builder;
                # stock compute_features wants a Scene only for initial_token.
                # Supply metadata only, never a Scene/frames/targets.
                metadata = SimpleNamespace(scene_metadata=SimpleNamespace(initial_token=token))

                class EvalFeatures:
                    def compute_features(self, agent_input):
                        return builders[0].compute_features(agent_input, metadata)

                item = DatasetSSL(loader, [EvalFeatures()], [], config, cache_path=None,
                                  append_token_to_batch=True, agent_input_only=True)[0]
                require(item[2] == token and set(item[1]) == {"dummy"})
                f = item[0]
                for key in ("ori_teacher", "ori", "status_feature"):
                    require(len(f[key]) == config.seq_len and all(
                        t.device.type == "cpu" and torch.isfinite(t).all().item() for t in f[key]))
                batch = default_collate([item])
            private["history_images"] = images
            private["input_contract"] = "DatasetSSL agent_input_only; metadata-only builder adapter; dummy target"
            stage = "stock checkpoint load on CPU"
            missing = []

            def note_missing(_module, incompatible):
                missing.extend(incompatible.missing_keys)

            handle = agent.register_load_state_dict_post_hook(note_missing)
            try:
                agent.initialize()
            finally:
                handle.remove()
            require(not any(key.startswith("model.teacher.") for key in missing), "checkpoint missing teacher state")
            agent.eval()

        def on_device(value):
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, dict):
                return {k: on_device(v) for k, v in value.items()}
            if isinstance(value, list):
                return [on_device(v) for v in value]
            if isinstance(value, tuple):
                return tuple(on_device(v) for v in value)
            return value

        stage = "CUDA memory immediately before transfer"
        gpu_memory("before_transfer")
        stage = "transfer to cuda:0"
        torch.cuda.reset_peak_memory_stats(device)
        gpu_work_start = monotonic()
        agent.to(device)
        batch = on_device(batch)
        torch.cuda.synchronize(device)
        cuda["transfer_wall_s"] = monotonic() - gpu_work_start
        require(all(t.device == device for t in (*agent.parameters(), *agent.buffers())))

        def array(value):
            require(torch.is_tensor(value) and value.device == device)
            return value.detach().cpu().numpy()

        def same(a, b):
            return a.dtype == b.dtype and np.array_equal(a, b) and a.tobytes() == b.tobytes()

        stage = "stock forward, capture disabled"
        with torch.no_grad():
            config.inference.export_candidates = False
            forward_start = monotonic()
            pred, _ = agent.forward(batch)
            torch.cuda.synchronize(device)
            cuda["capture_off_forward_wall_s"] = monotonic() - forward_start
            base = array(pred["final_traj"]).copy()
            require(base.shape == (1, horizon, 3) and base.dtype.kind == "f" and np.isfinite(base).all())
            require("final_selected_local_indices" not in pred["refinement"][-1])
            del pred
            stage = "stock forward, capture enabled"
            config.inference.export_candidates = True
            forward_start = monotonic()
            pred, _ = agent.forward(batch)
            torch.cuda.synchronize(device)
            cuda["capture_on_forward_wall_s"] = monotonic() - forward_start
        cuda.update(
            transfer_and_forwards_wall_s=monotonic() - gpu_work_start,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            peak_scope="process-local PyTorch allocator, not total device usage",
        )

        stage = "native candidate/selection contract"
        require(len(pred["refinement"]) == len(klist))
        final_stage = pred["refinement"][-1]
        pool, ids = map(array, (final_stage["trajs"], final_stage["indices_absolute"]))
        scores, selected = map(array, (final_stage["final_selection_scores"], final_stage["final_selected_local_indices"]))
        vocab, final = map(array, (pred["trajectory_vocab"], pred["final_traj"]))
        require(pool.shape == (1, count, horizon, 3) and final.shape == base.shape
                and vocab.shape == (n_vocab, horizon, 3) and ids.shape == scores.shape == (1, count)
                and selected.shape == (1,) and ids.dtype.kind in "iu" and selected.dtype.kind in "iu"
                and pool.dtype.kind == final.dtype.kind == scores.dtype.kind == "f"
                and all(np.isfinite(a).all() for a in (pool, final, scores)))
        pos = int(selected[0])
        require(0 <= pos < count and pos == int(np.argmax(scores[0]))
                and np.unique(ids).size == count and (ids >= 0).all() and (ids < n_vocab).all(),
                "invalid native selection index or candidate IDs")
        require(same(pool[0], vocab[ids[0]]) and same(pool[0, pos], final[0]),
                "native candidates or selected trajectory differ")
        require(same(base, final), "capture changed the stock final trajectory")

        stage = "private output"
        artifact = OUT / "poses.npz"
        with artifact.open("xb") as stream:
            np.savez_compressed(stream, candidate_poses=pool[0], candidate_ids=ids[0], selected_local=selected[0],
                                final_poses=final[0], capture_off_final_poses=base[0])
        with checked_file(artifact, 64 * MIB) as (stream, info):
            private["artifact"] = dict(name=artifact.name, sha256=digest(stream, info.st_size), bytes=info.st_size)
        private.update(
            status="complete", scenes=1, forwards=2, checkpoint_loads=1, capture_preserved_final=True,
            candidates=count, selected_local=pos, artifact_pose_dtype=pool.dtype.str,
            active_vocab_sha256=sha256(vocab.tobytes()).hexdigest(),
            pose_contract=dict(axes=["x_m", "y_m", "heading_rad"], frame="native local ego SE(2)",
                               reference="NAVSIM rear-axle convention; not recentered or independently calibrated",
                               samples=horizon, first_s=0.1, interval_s=0.1, last_s=4.0, includes_t0=False),
            wall_s=monotonic() - start, cpu_s=process_time() - cpu,
        )
        write_json("receipt.json", private)
        write_json("aggregate.json", dict(status="complete", scenes=1, candidates=count,
                                          samples=horizon, capture_preserved_final=True, **memory))
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()  # Private runtime.log only.
        reason = stage if not isinstance(exc, GateError) else stage + ": " + str(exc)
        private.update(status="incomplete", first_failure=reason, wall_s=monotonic() - start, cpu_s=process_time() - cpu)
        write_json("failure.json", private)
        write_json("aggregate.json", dict(status="incomplete", first_failure=reason, **memory))
        return 2


raise SystemExit(main())
PY
}

deadline=$(( $(date +%s) + 180 ))
launcher=${BASH_SOURCE[0]}
export deadline launcher gpu_index approved_train_plan_sha256 min_free_mib
export -f run_attempt
rc=0
remaining=$(( deadline - $(date +%s) ))
if (( remaining <= 0 || remaining > 180 )); then
  rc=124
else
  timeout --signal=KILL "${remaining}s" bash -c 'run_attempt' 2>/dev/null || rc=$?
fi
case "$rc" in
  0|2) exit "$rc" ;;  # Runtime already emitted a sanitized aggregate.
  20) reason='pinned checkout or launcher identity' ;;
  21) reason='private runtime directory or runner staging' ;;
  124|137) reason='wall budget reached or process killed' ;;
  *) reason='Astra container or runtime failed before an aggregate' ;;
esac
printf '{"status":"incomplete","first_failure":"%s"}\n' "$reason"
exit "$rc"
