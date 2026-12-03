"""Operator-only, identifier-only join for one frozen archived TRAIN example."""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import sys
from time import monotonic, process_time
from typing import Callable
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

if __package__:
    from . import cross_traffic_archive as archive
else:
    # -I -S excludes the checkout, site packages and PYTHONPATH by default.
    sys.path.append(str(Path(__file__).resolve().parent))
    import cross_traffic_archive as archive


AUDIT_ID = "drexdrive-cross-traffic/narrow-reader-v0"
SELECT_PREFIX = "drexdrive-cross-traffic/binding-smoke-v0:"
SCENES, DRIVES, POOL = 651, 32, 64
IDENTITY = archive.SOURCE / "artifacts/identity.json"
REQUEST = archive.SOURCE / "audit_request.json"
PACKAGE_MANIFEST = archive.PACKAGE / "package_manifest.json"
PINS = {
    IDENTITY: archive.ANCHOR,
    REQUEST: "b987ad5b8219605d64f25e674a1b3b0fb13a55a53ada1d3c3f1ef339650c72e1",
    PACKAGE_MANIFEST: "e49db0dbe49f4076794ad3c3c02e77558a4c57008e8023c1082d4ada7e88325c",
}
MAX_EXAMPLE = 16 << 20
MAX_HEADER = 1024
EXAMPLE_BASENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
OPEN_GATES = archive.OPEN_GATES[1:]
require = archive.require
Load = Callable[[Path, str], bytes]
Tick = Callable[[], None]


def pinned_doc(load: Load, path: Path, pin: str, label: str) -> dict:
    data = load(path, f"cannot read {label}")
    require(sha256(data).hexdigest() == pin, f"{label} SHA mismatch")
    return archive.document(data, f"invalid {label} JSON")


def select_token(members: dict[str, str]) -> str:
    require(bool(members), "empty pinned TRAIN membership")
    return min((sha256((SELECT_PREFIX + token).encode("ascii")).digest(), token)
               for token in members)[1]


def selected_rows(request: dict, inventory: dict, tick: Tick) -> tuple[str, int, tuple[int, ...]]:
    require(inventory.get("source_sha256") == archive.ANCHOR
            and inventory.get("experiment") == "drex-train651-route-ac-v1"
            and inventory.get("split") == archive.SPLIT, "inventory TRAIN identity mismatch")
    members = archive.scene_index(inventory.get("records"), "invalid or duplicate inventory scene", tick)
    require(len(members) == SCENES and len(set(members.values())) == DRIVES,
            "inventory scene/drive count mismatch")
    scenes = archive.scene_index(request.get("records"), "invalid or duplicate request scene", tick)
    require(scenes == members, "request/inventory scene-session mismatch")
    token = select_token(members)
    baseline = next(row.get("baseline_local") for row in request["records"] if row["token"] == token)
    require(type(baseline) is int and 0 <= baseline < POOL, "invalid pinned baseline local ID")

    candidates = request.get("candidates")
    require(isinstance(candidates, list) and len(candidates) == SCENES * POOL, "archive candidate count mismatch")
    local_to_vocab = {}
    for row in candidates:
        tick()
        require(isinstance(row, dict) and isinstance(row.get("token"), str) and row["token"] in scenes,
                "invalid or foreign archive candidate scene")
        if row["token"] != token:
            continue
        local, vocab = row.get("candidate_local"), row.get("candidate_vocab")
        require(type(local) is int and 0 <= local < POOL and local not in local_to_vocab,
                "invalid or duplicate selected local row")
        require(type(vocab) is int and vocab >= 0, "invalid pinned candidate vocab ID")
        local_to_vocab[local] = vocab
    require(len(local_to_vocab) == POOL, "selected local rows do not cover 0..63")
    vocab_ids = tuple(local_to_vocab[i] for i in range(POOL))
    require(len(set(vocab_ids)) == POOL, "duplicate pinned candidate vocab IDs")
    return token, baseline, vocab_ids


def is_scene_basename(part: str, token: str) -> bool:
    return bool(re.fullmatch(r"[a-f0-9]{16}", token)
                and EXAMPLE_BASENAME.fullmatch(part) and part.count(token) == 1)


def example_entry(manifest: dict, token: str, tick: Tick) -> tuple[str, int, str]:
    files = manifest.get("files")
    require(isinstance(files, dict), "unsupported package manifest file index")
    prefix = "bundle/examples/"
    entries = []
    for path, entry in files.items():
        tick()
        if not path.startswith(prefix):
            continue
        part = path[len(prefix):]
        if token not in part:
            continue
        require(is_scene_basename(part, token), "unsafe selected example manifest path")
        entries.append((part, entry))
    require(len(entries) == 1, "selected example manifest entry missing or not unique")
    part, entry = entries[0]
    require(isinstance(entry, dict), "invalid selected example manifest metadata")
    size, pin = entry.get("size"), entry.get("sha256")
    require(type(size) is int and 0 < size <= MAX_EXAMPLE and isinstance(pin, str)
            and re.fullmatch(r"[a-f0-9]{64}", pin) is not None, "invalid selected example size or SHA")
    return part, size, pin


def read_example(token: str, part: str, size: int) -> bytes:
    """Linux-only: open exactly one regular file relative to no-follow directory FDs."""
    require(is_scene_basename(part, token) and 0 < size <= MAX_EXAMPLE, "unsafe selected example input")
    try:
        with ExitStack() as stack:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            parent = os.open("/", flags)
            stack.callback(os.close, parent)
            for name in (*archive.PACKAGE.parts[1:], "bundle", "examples"):
                parent = os.open(name, flags, dir_fd=parent)
                stack.callback(os.close, parent)
            fd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size == size, "selected example size/type mismatch")
                return stream.read(size + 1)
    except OSError:
        raise archive.GateError("cannot safely open selected example") from None


def integer_npy(blob: bytes, shapes: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    # Narrow NPY v1/v2 parser. No general NumPy loader, object arrays or pickle.
    require(blob[:6] == b"\x93NUMPY" and blob[6:8] in (b"\x01\x00", b"\x02\x00"),
            "unsupported selected NPY signature/version")
    start = 10 if blob[6] == 1 else 12
    header_len = int.from_bytes(blob[8:start], "little")
    end = start + header_len
    require(0 < header_len <= MAX_HEADER and end <= len(blob) and blob[end - 1:end] == b"\n",
            "invalid selected NPY header length")
    try:
        node = ast.parse(blob[start:end].decode("ascii").strip(), mode="eval").body
        require(isinstance(node, ast.Dict) and len(node.keys) == 3, "invalid selected NPY header")
        header = ast.literal_eval(node)
    except (ValueError, SyntaxError, RecursionError):
        raise archive.GateError("invalid selected NPY header") from None
    require(set(header) == {"shape", "fortran_order", "descr"} and type(header["fortran_order"]) is bool,
            "invalid selected NPY header fields")
    shape, dtype = header["shape"], header["descr"]
    require(type(shape) is tuple and all(type(dim) is int for dim in shape) and shape in shapes,
            "selected NPY shape mismatch")
    require(isinstance(dtype, str) and re.fullmatch(r"(?:[<>][iu][248]|\|[iu]1)", dtype) is not None,
            "unsupported selected NPY integer dtype")
    width = int(dtype[2])
    require(len(blob) - end == (shape[0] if shape else 1) * width, "selected NPY payload size mismatch")
    return tuple(int.from_bytes(blob[i:i + width], "big" if dtype[0] == ">" else "little",
                                signed=dtype[1] == "i") for i in range(end, len(blob), width))


def decode_example(blob: bytes) -> tuple[tuple[int, ...], int]:
    require(blob.startswith(b"PK\x03\x04"), "unsupported selected example format (expected NPZ/ZIP)")
    try:
        with ZipFile(BytesIO(blob)) as zf:
            def read(name: str, shapes: tuple[tuple[int, ...], ...], count: int) -> tuple[int, ...]:
                items = [info for info in zf.infolist() if info.filename == name]
                require(len(items) == 1, "required NPY member missing or duplicated")
                info = items[0]
                limit = 12 + MAX_HEADER + 8 * count
                require(info.orig_filename == name and not stat.S_ISLNK(info.external_attr >> 16)
                        and info.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                        and not (info.flag_bits & 1) and 0 < info.file_size <= limit,
                        "unsupported required NPY member")
                with zf.open(info) as member:
                    data = member.read(limit + 1)
                require(len(data) == info.file_size, "required NPY member length mismatch")
                return integer_npy(data, shapes)

            ids = read("candidate_ids.npy", ((POOL,),), POOL)
            baseline, = read("selected_local.npy", ((), (1,)), 1)
            return ids, baseline
    except archive.GateError:
        raise
    except Exception:
        raise archive.GateError("invalid selected ZIP or required member") from None


def join(load: Load, load_example: Callable[[str, str, int], bytes], staging: Path, tick: Tick) -> dict:
    identity = pinned_doc(load, IDENTITY, PINS[IDENTITY], "archive identity")
    require(identity.get("request_sha256") == PINS[REQUEST], "archive identity/request link mismatch")
    request = pinned_doc(load, REQUEST, PINS[REQUEST], "audit request")
    require(request.get("package_manifest_sha256") == PINS[PACKAGE_MANIFEST],
            "archive request/manifest link mismatch")
    manifest = pinned_doc(load, PACKAGE_MANIFEST, PINS[PACKAGE_MANIFEST], "package manifest")
    inventory = pinned_doc(load, staging / "inventory.json", archive.INVENTORY_SHA, "TRAIN inventory")
    token, baseline, expected_ids = selected_rows(request, inventory, tick)
    part, size, pin = example_entry(manifest, token, tick)
    tick()
    blob = load_example(token, part, size)
    require(len(blob) == size, "selected example byte count mismatch")
    require(sha256(blob).hexdigest() == pin, "selected example SHA mismatch")
    tick()
    ids, selected = decode_example(blob)
    require(0 <= selected < POOL and selected == baseline, "selected local does not match pinned baseline")
    require(ids == expected_ids, "candidate IDs do not align by local row")
    tick()
    return {"linked_scenes": 1, "linked_candidate_rows": POOL, "stock_baseline_linked": True}


def receipt() -> dict:
    return {"audit_id": AUDIT_ID, "split": archive.SPLIT, "status": "incomplete", "pilot_ready": False,
            "open_gates": ("original_stock_baseline_id", *OPEN_GATES), "model": None, "scorer": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--remaining", type=int, required=True)
    parser.add_argument("--staging", required=True)
    args = parser.parse_args()
    start, cpu = monotonic(), process_time()
    report = receipt()

    def tick() -> None:
        require(monotonic() - start < args.remaining, "wall budget reached")

    def load(path: Path, reason: str) -> bytes:
        tick()
        data = archive.read_metadata(path, reason)
        tick()
        return data

    try:
        require(re.fullmatch(r"[a-f0-9]{40}", args.revision) is not None
                and re.fullmatch(r"/tmp/drex-cross-traffic-narrow\.[A-Za-z0-9]+", args.staging) is not None
                and 0 < args.remaining <= 60, "invalid Astra launch arguments")
        require(sys.platform == "linux" and sys.version_info[:3] == (3, 9, 23)
                and Path(sys.executable) == archive.PYTHON and Path.cwd() == archive.REPO
                and Path(__file__).resolve() == archive.REPO / "scripts/drex_drive/cross_traffic_narrow_reader.py"
                and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
                and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "use the pinned Astra CPU launcher")
        report.update(revision=args.revision, python="3.9.23", requested_wall_s=60)
        counts = join(load, read_example, Path(args.staging), tick)
        report.update(counts, status="complete", open_gates=OPEN_GATES,
                      inventory_sha256=archive.INVENTORY_SHA, archive_identity_sha256=PINS[IDENTITY],
                      audit_request_sha256=PINS[REQUEST], package_manifest_sha256=PINS[PACKAGE_MANIFEST])
    except archive.GateError as exc:
        report["first_failure"] = str(exc)
    except Exception:
        report["first_failure"] = "unexpected narrow reader error"
    report.update(runtime_wall_s=round(monotonic() - start, 3), runtime_cpu_s=round(process_time() - cpu, 3))
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
