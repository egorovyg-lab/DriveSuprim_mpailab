from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from warnings import catch_warnings, simplefilter
from zipfile import ZIP_DEFLATED, ZipFile

from . import cross_traffic_narrow_reader as reader


class LauncherBudgetTests(unittest.TestCase):
    def test_expired_exec_does_not_start_and_hung_preflight_cannot_continue(self):
        launcher = Path(__file__).with_name("run_cross_traffic_narrow_reader.sh")
        # Exercise the production run_attempt, but not the entry point, Docker,
        # real Git, inventory, archive, or Python in the container.
        functions, delimiter, _ = launcher.read_text(encoding="utf-8").partition(
            "\ndeadline=$(( $(date +%s) + 60 ))")
        self.assertTrue(delimiter)
        harness = r"""
host_repo=$(pwd -P)
repo=$host_repo
inventory=$(mktemp)
out=$(mktemp -d)
trap 'rm -f -- "$inventory" "$out/started" "$out/survived"; rmdir -- "$out"' EXIT
inventory=$(realpath -e -- "$inventory")
export out
docker() {
  case "$1" in
    inspect) printf 'bind|%s|%s\n' "$host_repo" "$repo";;
    exec)
      [[ $2 == -i && $3 == -w && $4 == "$repo" && $5 == "$container" ]] || return 99
      shift 5
      in_mock_container=1 "$@"
      ;;
    *) return 99;;
  esac
}
check_tree='
  if [[ ${in_mock_container-} == 1 ]]; then
    : > "$out/started"
    sleep 4
    : > "$out/survived"
    exit 1
  fi
'
printf -v now '%(%s)T' -1
deadline=$now
rc=0
run_attempt || rc=$?
[[ $rc == 124 && ! -e $out/started ]]
printf -v now '%(%s)T' -1
deadline=$(( now + 4 ))
rc=0
run_attempt || rc=$?
[[ $rc == 137 && -e $out/started ]]
sleep 4
[[ ! -e $out/survived ]]
"""
        result = subprocess.run(
            ["bash", "-s", "--", "a" * 40], input=(functions + "\n" + harness).encode(),
            capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))


TOKENS = ("1" * 16, "2" * 16)
SELECTED = min(TOKENS, key=lambda token: sha256(
    ("drexdrive-cross-traffic/binding-smoke-v0:" + token).encode()).hexdigest())
NAME = "archived_" + SELECTED + ".unverified"
BASELINE = 10
IDS = tuple(range(123456, 123520))
STAGING = Path("synthetic-staging")


def npy(values, shape, dtype="<i4", version=1):
    head = repr(dict(descr=dtype, fortran_order=False, shape=shape)).encode("ascii")
    width = 2 if version == 1 else 4
    head += b" " * (-(8 + width + len(head) + 1) % 64) + b"\n"
    payload = b"".join(v.to_bytes(int(dtype[-1]), "big" if dtype[0] == ">" else "little",
                                  signed=dtype[1] == "i") for v in values)
    return b"\x93NUMPY" + bytes((version, 0)) + len(head).to_bytes(width, "little") + head + payload


def packed(*, ids=None, selected=None, extra=()):
    members = [("candidate_ids.npy", npy(IDS, (64,)) if ids is None else ids),
               ("selected_local.npy", npy((BASELINE,), ()) if selected is None else selected),
               *extra]
    stream = BytesIO()
    with catch_warnings(), ZipFile(stream, "w", compression=ZIP_DEFLATED) as zf:
        simplefilter("ignore", UserWarning)
        for name, value in members:
            zf.writestr(name, value)
    return stream.getvalue()


def metadata(blob):
    records = [{"token": t, "session_id": "private-" + str(i), "baseline_local": BASELINE}
               for i, t in enumerate(TOKENS)]
    inventory = {"records": records, "source_sha256": reader.archive.ANCHOR,
                 "experiment": "drex-train651-route-ac-v1", "split": reader.archive.SPLIT}
    request = {"records": [row.copy() for row in reversed(records)], "candidates": [
        {"token": t, "candidate_local": i, "candidate_vocab": IDS[i], "expected_raw": "private-score"}
        for t in TOKENS for i in reversed(range(64))]}
    manifest = {"files": {"bundle/examples/" + NAME: {"size": len(blob), "sha256": sha256(blob).hexdigest()},
                          "bundle/examples/" + next(t for t in TOKENS if t != SELECTED): {},
                          "bundle/images/private-image": {}}}
    return request, inventory, manifest


class NarrowReaderTests(unittest.TestCase):
    def run_join(self, blob, *, mutate=None, wrong_doc=None, wrong_bytes=None, opens=None):
        request, inventory, manifest = metadata(blob)
        if mutate is not None:
            mutate(request, inventory, manifest)
        encode = lambda obj: json.dumps(obj).encode()
        digest = lambda data: sha256(data).hexdigest()
        files = {reader.PACKAGE_MANIFEST: encode(manifest)}
        request["package_manifest_sha256"] = digest(files[reader.PACKAGE_MANIFEST])
        files[reader.REQUEST] = encode(request)
        files[reader.IDENTITY] = encode({"request_sha256": digest(files[reader.REQUEST])})
        inv = encode(inventory)
        pins = {path: digest(data) for path, data in files.items()}
        files[STAGING / "inventory.json"] = inv
        if wrong_doc is not None:
            files[wrong_doc] += b"\n"
        opens = [] if opens is None else opens

        def load(path, _):
            opens.append(path)
            return files[path]

        def example(token, part, size):
            opens.append(part)
            self.assertEqual((token, part, size), (SELECTED, NAME, len(blob)))
            return blob if wrong_bytes is None else wrong_bytes

        with patch.object(reader, "PINS", pins), patch.object(reader.archive, "INVENTORY_SHA", digest(inv)), \
                patch.object(reader, "SCENES", 2), patch.object(reader, "DRIVES", 2):
            return reader.join(load, example, STAGING, lambda: None)

    def test_exact_join_and_only_two_members_opened(self):
        blob = packed(ids=npy(IDS, (64,), dtype=">u8", version=2),
                      selected=npy((BASELINE,), (1,), dtype="|i1"),
                      extra=(("ego_status.npy", b"unreadable"),
                             ("selection_scores.npy", b"unreadable"),
                             ("../vocab.npy", b"unreadable")))
        original_open = ZipFile.open
        members, opens = [], []

        def watch(zf, entry):
            members.append(entry.filename)
            return original_open(zf, entry)

        with patch.object(ZipFile, "open", watch):
            counts = self.run_join(blob, opens=opens)
        self.assertEqual(counts, {"linked_scenes": 1, "linked_candidate_rows": 64, "stock_baseline_linked": True})
        self.assertEqual(members, ["candidate_ids.npy", "selected_local.npy"])
        self.assertEqual(opens, [reader.IDENTITY, reader.REQUEST, reader.PACKAGE_MANIFEST,
                                 STAGING / "inventory.json", NAME])
        report = {**reader.receipt(), **counts, "status": "complete", "open_gates": reader.OPEN_GATES}
        self.assertFalse(report["pilot_ready"])
        self.assertEqual(report["open_gates"], reader.archive.OPEN_GATES[1:])
        output = json.dumps(report)
        for secret in (*TOKENS, NAME, "private-", str(IDS[0]), "candidate_ids", "expected_raw", "baseline_local"):
            self.assertNotIn(secret, output)

    def test_wrong_identity_or_manifest_pin_stops_before_example(self):
        for path in (reader.IDENTITY, reader.REQUEST, reader.PACKAGE_MANIFEST, STAGING / "inventory.json"):
            opens = []
            with self.subTest(path=path.name), self.assertRaisesRegex(reader.archive.GateError, "SHA mismatch"):
                self.run_join(packed(), wrong_doc=path, opens=opens)
            self.assertEqual(opens[-1], path)
            self.assertNotIn(NAME, opens)

    def test_one_token_bound_canonical_manifest_child(self):
        replacements = ("bundle/examples/" + SELECTED + ".second",
                         "bundle/examples/a/../" + NAME, "/bundle/examples/" + NAME,
                         "bundle/examples/" + SELECTED + ".bad\\part",
                         "bundle/examples/" + SELECTED + "_" + SELECTED)
        for path in replacements:
            opens = []

            def mutate(_req, _inv, manifest):
                files = manifest["files"]
                entry = files["bundle/examples/" + NAME]
                if path != replacements[0]:
                    del files["bundle/examples/" + NAME]
                files[path] = entry

            with self.subTest(path=path), self.assertRaisesRegex(reader.archive.GateError, "manifest"):
                self.run_join(packed(), mutate=mutate, opens=opens)
            self.assertNotIn(NAME, opens)

    def test_bad_path_or_symlink_gate_does_not_fall_back(self):
        with patch.object(reader.os, "open") as opener:
            with self.assertRaisesRegex(reader.archive.GateError, "unsafe"):
                reader.read_example(SELECTED, "../" + NAME, 1)
            opener.assert_not_called()
        with patch.object(reader.os, "O_NOFOLLOW", 8, create=True), \
                patch.object(reader.os, "O_DIRECTORY", 16, create=True), \
                patch.object(reader.os, "O_NONBLOCK", 32, create=True), patch.object(reader.os, "close"), \
                patch.object(reader.os, "open", side_effect=[*range(1, 8), OSError("private path")]) as opener:
            with self.assertRaisesRegex(reader.archive.GateError, "^cannot safely open selected example$"):
                reader.read_example(SELECTED, NAME, 1)
            self.assertEqual(len(opener.call_args_list), 8)
            self.assertEqual(opener.call_args.args, (NAME, os.O_RDONLY | 8 | 32))
            self.assertEqual(opener.call_args.kwargs, {"dir_fd": 7})
            self.assertTrue(all(call.args[1] & 8 for call in opener.call_args_list))

    def test_same_bytes_verified_before_decoding(self):
        blob = packed()
        for bad, reason in ((b"x", "byte count"), (b"x" * len(blob), "SHA mismatch")):
            with patch.object(reader, "decode_example") as decode, \
                    self.assertRaisesRegex(reader.archive.GateError, reason):
                self.run_join(blob, wrong_bytes=bad)
            decode.assert_not_called()

    def test_format_shape_dtype_and_duplicate_members_fail_closed(self):
        for blob, reason in (
            (b"not a zip", "format"),
            (packed(ids=npy(IDS, (64, 1))), "shape"),
            (packed(selected=npy((0, 0), (2,))), "shape"),
            (packed(ids=npy(IDS, (64,)).replace(b"<i4", b"<f4")), "dtype"),
            (packed(ids=npy(IDS, (64,)).replace(b"<i4", b"|O ")), "dtype"),
            (packed(ids=b"x" * 2000), "unsupported required"),
            (packed(extra=(("candidate_ids.npy", b"duplicate"),)), "duplicated"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(reader.archive.GateError, reason):
                self.run_join(blob)

    def test_baseline_and_ordered_candidate_ids_must_match_exactly(self):
        for selected in (-1, 64, BASELINE + 1):
            with self.subTest(selected=selected), self.assertRaisesRegex(reader.archive.GateError, "pinned baseline"):
                self.run_join(packed(selected=npy((selected,), ())))
        for ids in (IDS[::-1], (*IDS[:-1], IDS[0]), (*IDS[:-1], 999999)):
            with self.assertRaisesRegex(reader.archive.GateError, "do not align"):
                self.run_join(packed(ids=npy(ids, (64,))))

    def test_selected_row_and_membership_constraints(self):
        def duplicate_token(_, inv, __):
            inv["records"][1] = inv["records"][0]

        def break_selected(req, _, __, key="candidate_local", value=62):
            row = next(r for r in req["candidates"] if r["token"] == SELECTED and r["candidate_local"] == 63)
            row[key] = value

        for mutate, reason in ((duplicate_token, "duplicate inventory"),
                               (break_selected, "duplicate selected local"),
                               (lambda *args: break_selected(*args, key="candidate_vocab", value=IDS[0]),
                                "duplicate pinned candidate"),
                               (lambda *args: break_selected(*args, key="token", value="foreign"), "foreign")):
            with self.assertRaisesRegex(reader.archive.GateError, reason):
                self.run_join(packed(), mutate=mutate)


if __name__ == "__main__":
    unittest.main()
