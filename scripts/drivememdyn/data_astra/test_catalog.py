"""Small synthetic engineering evidence, not real-data/benchmark acceptance.

python -B -m unittest discover -s scripts/drivememdyn/data_astra -p test_catalog.py -v
All synthetic disk writes are temporary and confined to this source directory.
"""
import ast
import copy
import hashlib
import io
import json
import pickle
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import audit_camera_archives as a3
import audit_metadata as a2
import audit_stride as a4
import catalog_build as build
import catalog_inputs as inputs
import catalog_run as run
import catalog_tables as tables
from freeze_groups import EXPECTED, ROLES


HERE = Path(__file__).resolve().parent
LOG = "2021.01.01_veh-01_000_100"
SID = "2021.01.01_veh-01"


def temporary():
    return tempfile.TemporaryDirectory(prefix="_a7_synthetic_", dir=str(HERE))


def source_frames(n=36):
    result = []
    for i in range(n):
        result.append(dict(
            token=f"token-{i:03d}", scene_token="scene", log_name=LOG,
            timestamp=i*500000, map_location="us-ma-boston", roadblock_ids=["road"],
            driving_command=[0, 1, 0, 0], ego_dynamic_state=[2, 0, 0, 0],
            ego2global_translation=[0, 0, 0], ego2global_rotation=[1, 0, 0, 0],
            anns=dict(gt_boxes=[], gt_names=[], gt_velocity_3d=[], instance_tokens=[], track_tokens=[]),
            traffic_lights=[], lidar_path=f"{LOG}/LIDAR/{i}.pcd",
            cams={cam: dict(data_path=f"{LOG}/{cam}/{i}.jpg") for cam in a3.CAMERAS}))
    return result


def fixture():
    source = source_frames()
    frames = [build.observation(LOG, SID, i, f) for i, f in enumerate(source[:16])]
    points = {}
    for i, keep in ((10, True), (15, False)):
        p = dict(log=LOG, prefix=SID, token=source[i]["token"], index=i,
                 time_us=source[i]["timestamp"], keep=keep, cell="us-ma-boston/forward")
        points[p["token"]] = p
    inventory = [dict(p, role="bank",
                      frame_ids=[f["token"] for f in frames[p["index"]-10:p["index"]+1]])
                 for p in points.values()]
    cameras = [dict(path=p, archive="openscene_sensor_trainval_camera_13.tgz",
                    member="/".join((*a3.PREFIX, p)), size=3, sha256=tables.sha(p.encode()))
               for f in frames for p in f["camera_paths"]]
    donors = {"token-010"}
    bank_history, bank_frames, bank_cameras = tables.projection(inventory, frames, cameras, donors)
    rows = dict(inventory=inventory, frames=frames, cameras=cameras, bank_history=bank_history,
                bank_frames=bank_frames, bank_cameras=bank_cameras,
                offline_checks=[build.offline_check(source, points["token-010"])],
                artifacts=[dict(token="token-010", cache="not_generated",
                                candidates="not_generated", scores="not_generated")])
    return ({n: tables.ordered(n, r) for n, r in rows.items()}, points,
            {SID: dict(role="bank")}, donors, source)


def authorized_fixture():
    """Exact A6 role sizes/8511 points/99 logs, with no real identifiers or data."""
    points, assigned, audit = {}, {}, {}
    group_index = 0
    for role, (ngroups, nkeep, nreserve) in EXPECTED.items():
        status = next(k for k, v in ROLES.items() if v == role)
        for j in range(ngroups):
            sid = f"synthetic_veh-{group_index:03d}"
            history = {"synthetic": "train" if role == "bank" else "development"}
            group_points = []
            keep = nkeep//ngroups + (j < nkeep % ngroups)
            reserve = nreserve//ngroups + (j < nreserve % ngroups)
            for k in range(keep+reserve):
                # Extra 30 logs produce exactly 99 logs across the 69 groups.
                log = sid + ("_001_002" if group_index < 30 and k % 2 else "_000_001")
                token = f"{group_index}-{k}"
                point = dict(token=token, log=log, prefix=sid, index=k+10,
                             time_us=(k+10)*500000, keep=k < keep, cell="city/forward")
                points[token] = point
                group_points.append(dict(token=token, keep=k < keep))
            audit[sid] = dict(status=status, history=history, flags=[],
                              counts=dict(all=keep+reserve, keep=keep))
            assigned[sid] = dict(role=role, history=history, flags=[], sources=[], points=group_points)
            group_index += 1
    summary = {role: dict(groups=n, keep=k, reserve=r) for role, (n, k, r) in EXPECTED.items()}
    roles = dict(schema="dataastra-group-roles-v1", scope="A7_inventory_only",
                 query_authorized=False, active_rule="bank AND keep", warnings=[],
                 groups=assigned, summary=summary)
    return roles, dict(groups=audit, overlap_pairs=[]), dict(
        inventory_only=list(points.values()), source_sha256=inputs.A3_SHA,
        history_s=5, step_us=2500000)


class CatalogTests(unittest.TestCase):
    def test_exact_authorization_and_rejections(self):
        roles, audit, stride = authorized_fixture()
        points, donors = inputs.authorized_points(roles, audit, stride)
        self.assertEqual((len(points), len(donors)), (8511, 1182))
        mutations = [
            lambda r, a, s: s["inventory_only"][0].update(token="foreign"),
            lambda r, a, s: s["inventory_only"][0].update(keep=False),
            lambda r, a, s: s.update(source_sha256="changed"),
            lambda r, a, s: r["groups"][next(iter(r["groups"]))].update(role="protected"),
            lambda r, a, s: s["inventory_only"].append(s["inventory_only"][0]),
            lambda r, a, s: r.update(query_authorized=True),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                r, a, s = copy.deepcopy((roles, audit, stride))
                mutate(r, a, s)
                with self.assertRaises((ValueError, KeyError)):
                    inputs.authorized_points(r, a, s)
        with self.assertRaises(ValueError):
            json.loads('{"key":1,"key":2}', object_pairs_hook=inputs.unique)

    def test_roundtrip_counts_and_isolation(self):
        rows, points, groups, donors, _ = fixture()
        result = tables.verify(rows, points, groups, donors)
        self.assertEqual(result["donor_frame_references"], 11)
        self.assertEqual(result["donor_camera_references"], 33)
        self.assertEqual(len(rows["bank_frames"]), 11)
        self.assertTrue(rows["offline_checks"][0]["passed"])
        with temporary() as tmp:
            out = Path(tmp)
            manifest = tables.persist(out, rows, points, groups, donors, dict(synthetic=True))
            self.assertEqual(tables.verify_saved(out, points, groups, donors), manifest)
            self.assertFalse(manifest["usable_as_memory"])
            path = out / "bank_frames.jsonl"
            path.write_bytes(path.read_bytes() + b"{}\n")
            with self.assertRaisesRegex(ValueError, "damaged"):
                tables.verify_saved(out, points, groups, donors)

    def test_load_inputs_integration_with_synthetic_reports(self):
        roles, audit, stride = authorized_fixture()
        with temporary() as tmp:
            home = Path(tmp).resolve()
            navtest = home / "navtest.yaml"
            history = home / "history.json"
            history.write_text("{}", encoding="utf-8")  # resolve(strict=True), no actual historical data
            stride_path = str(home / "dataastra-a4.VOzKJbp7/stride.json")
            audit["inputs"] = {stride_path: inputs.STRIDE_SHA}
            roles["inputs"] = dict(audit["inputs"], **{str(history): "c"*64, str(navtest): "d"*64})
            navraw = ("name: synthetic\nlog_names:\n"
                      + "".join(f"  - 'navtest_veh-{i}_000_001'\n" for i in range(44))
                      + "\ntokens:\n" + "".join(f"  - 'nav-{i}'\n" for i in range(12146))).encode()
            payloads = {
                "roles.json": tables.canonical(roles), "groups.json": tables.canonical(audit),
                "stride.json": tables.canonical(stride),
                "archives.json": tables.canonical(dict(navtrain_sha256="e"*64)),
                "metadata.json": b'{"synthetic":true}',
                "decode.json": tables.canonical(dict(summary=dict(passed=True, A3_sha256=inputs.A3_SHA,
                                                                  inventory_sha256=inputs.INVENTORY_SHA))),
                "history.json": tables.canonical(dict(log_sha256={LOG: "a"*64})),
                "navtest.yaml": navraw, "navtrain.yaml": b"synthetic config\n",
            }

            def read(path, hashes, expected=None):
                digest = expected or roles["inputs"].get(str(path))
                self.assertIsNotNone(digest)
                hashes[str(path)] = digest
                return payloads[path.name]

            with patch.object(inputs.Path, "home", return_value=home), \
                    patch.object(inputs, "NAVTEST", navtest), \
                    patch.object(inputs, "ROOT", home), \
                    patch.object(inputs, "read", side_effect=read):
                loaded = inputs.load_inputs()
            self.assertEqual((len(loaded["points"]), len(loaded["donors"])), (8511, 1182))
            self.assertEqual(loaded["historical_log_hashes"], {LOG: ["a"*64]})
            self.assertEqual(loaded["navtrain"], "synthetic config\n")
            self.assertEqual(len(loaded["navtest"]["tokens"]), 12146)

    def test_negative_joins_and_undeclared_fields(self):
        rows, points, groups, donors, _ = fixture()
        mutations = [
            lambda r: r["inventory"][0].update(role="protected"),
            lambda r: r["inventory"][0].update(keep=False),
            lambda r: r["inventory"][0].update(token="foreign"),
            lambda r: r["inventory"][0]["frame_ids"].__setitem__(0, "token-015"),
            lambda r: r["frames"][0].update(log_name="other_log"),
            lambda r: r["frames"][0].update(timestamp_us=600000),
            lambda r: r["frames"][0]["camera_paths"].pop(),
            lambda r: r["frames"][0]["camera_paths"].__setitem__(0, r["frames"][0]["camera_paths"][1]),
            lambda r: r["frames"][0]["camera_paths"].__setitem__(0, r["frames"][1]["camera_paths"][0]),
            lambda r: r["frames"].append(r["frames"][0]),
            lambda r: r["bank_frames"][0].update(roadblock_ids=["forbidden"]),
            lambda r: r["bank_history"][0].update(offline_passed=True),
            lambda r: r["bank_frames"].append(r["frames"][-1]),
            lambda r: r["cameras"][0].update(sha256="invalid"),
        ]
        for mutation in mutations:
            r = copy.deepcopy(rows)
            mutation(r)
            with self.subTest(mutation=mutation), self.assertRaises((ValueError, KeyError)):
                tables.verify(r, points, groups, donors)

    def test_future_changes_do_not_change_history(self):
        rows, points, groups, donors, source = fixture()
        before = {name: tables.encoded(name, rows[name]) for name in
                  ("bank_history", "bank_frames", "bank_cameras")}
        altered = copy.deepcopy(source)
        for f in altered[11:]:
            f["ego_dynamic_state"] = [999]*4
            f["driving_command"] = [1, 0, 0, 0]
            f["roadblock_ids"] = []
            f["anns"] = {}
            f["timestamp"] = -1
        # Reconstruct the fixed center directly from original per-frame fields.
        original_frames = [build.observation(LOG, SID, i, altered[i]) for i in range(11)]
        history, frames, cameras = tables.projection(
            rows["inventory"], original_frames, rows["cameras"], donors)
        for name, result in zip(before, (history, frames, cameras)):
            self.assertEqual(before[name], tables.encoded(name, result))
        self.assertFalse(build.offline_check(altered, points["token-010"])["passed"])

    def test_canonical_traversal_independence(self):
        rows, points, groups, donors, _ = fixture()
        hashes = {n: tables.sha(tables.encoded(n, r)) for n, r in rows.items()}
        reversed_rows = {n: [dict(reversed(list(row.items()))) for row in reversed(r)]
                         for n, r in reversed(list(rows.items()))}
        self.assertEqual(hashes, {n: tables.sha(tables.encoded(n, r)) for n, r in reversed_rows.items()})
        with temporary() as one, temporary() as two:
            a = tables.persist(Path(one), rows, points, groups, donors,
                               dict(runtime=dict(elapsed_s=1), execution=dict(path=one)))
            b = tables.persist(Path(two), reversed_rows, points, groups, donors,
                               dict(runtime=dict(elapsed_s=9), execution=dict(path=two)))
            self.assertEqual(a["content_sha256"], b["content_sha256"])
            self.assertNotEqual(a["report"]["sha256"], b["report"]["sha256"])

    def test_partial_only_on_validation_error(self):
        rows, points, groups, donors, _ = fixture()
        rows["bank_history"][0]["future_status"] = "forbidden"
        with temporary() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                tables.persist(out, rows, points, groups, donors, dict(synthetic=True))
            self.assertFalse((out / "manifest.json").exists())
            self.assertTrue(list(out.glob("*.partial")))

    def test_host_normal_entry_with_mock_transport_no_docker(self):
        rows, points, groups, donors, _ = fixture()
        local_inputs = dict(points=points, groups=groups, donors=sorted(donors), hashes={})

        def fake_git(*args):
            return {"branch": "DriveMemDyn-DataAstra", "status": "", "rev-parse": "48f8cea"}[args[0]]

        def transport(command, input, stdout, stderr):
            self.assertIn("CUDA_VISIBLE_DEVICES=", command)
            self.assertIn("-Bu", command)
            self.assertEqual(json.loads(input)["inputs"]["points"], points)
            stdout.write(tables.canonical(dict(tables=rows, report=dict(synthetic=True))))
            return SimpleNamespace(returncode=0)

        with temporary() as tmp:
            out = Path(tmp) / "output"
            out.mkdir()
            with patch.object(run.sys, "argv", ["catalog_run.py"]), \
                    patch.object(run.socket, "gethostname", return_value="astra"), \
                    patch.object(run.getpass, "getuser", return_value="egorov"), \
                    patch.object(run, "git", side_effect=fake_git), \
                    patch.object(run, "load_inputs", return_value=local_inputs), \
                    patch.object(run.tempfile, "mkdtemp", return_value=str(out)), \
                    patch.object(run.shutil, "disk_usage", return_value=SimpleNamespace(free=20*1024**3)), \
                    patch.object(run.subprocess, "check_output", return_value="sha256:synthetic"), \
                    patch.object(run.subprocess, "run", side_effect=transport), \
                    patch.object(run.sys, "stdout", io.StringIO()):
                run.main()
            tables.verify_saved(out, points, groups, donors)
            self.assertFalse((out / "transport.json.partial").exists())

    def test_host_guard_blocks_before_data_or_docker(self):
        with patch.object(run.sys, "argv", ["catalog_run.py"]), \
                patch.object(run.socket, "gethostname", return_value="not-astra"), \
                patch.object(run, "load_inputs") as load, \
                patch.object(run.subprocess, "run") as docker:
            with self.assertRaisesRegex(ValueError, "Expected egorov@astra"):
                run.main()
            load.assert_not_called()
            docker.assert_not_called()

    def test_metadata_a4_replay_and_historical_raw_hash(self):
        source = source_frames()
        raw = (f"num_history_frames: 4\nnum_future_frames: 10\nframe_interval: 1\nhas_route: true\n"
               f"max_scenes: null\nlog_names: ['{LOG}']\n"
               f"tokens: {[f['token'] for f in source]}\n").encode()
        images = {p for f in source for p in a3.camera_paths(LOG, f)}
        with temporary() as tmp:
            path = Path(tmp) / (LOG + ".pkl")
            payload = pickle.dumps(source)
            path.write_bytes(payload)
            hashes, results = {}, []
            root = build.HashedRoot(Path(tmp), hashes, {LOG: [tables.sha(payload)]})

            def observe(name, row, frames, t, breaks, valid, poses, selected):
                results.extend(a4.select(frames, t, breaks, valid, poses, selected, name, SID, images))

            metadata = a2.audit(root, raw, observe)
            self.assertEqual(metadata["summary"]["audited"], 1)
            self.assertEqual(hashes[LOG+".pkl"], tables.sha(payload))
            self.assertEqual([p["index"] for p in results], list(range(10, 26)))
            self.assertEqual([p["index"] for p in results if p["keep"]], [10, 15, 20, 25])
            with self.assertRaises(ValueError):
                build.HashedPath(path, {}, {LOG: ["0"*64]}).open("rb")

    def test_synthetic_build_through_real_scanners_and_saved_verifier(self):
        """Only fixed real-dataset counts are substituted, never join/safety rules."""
        source = source_frames()
        raw = (f"num_history_frames: 4\nnum_future_frames: 10\nframe_interval: 1\nhas_route: true\n"
               f"max_scenes: null\nlog_names: ['{LOG}']\n"
               f"tokens: {[f['token'] for f in source]}\n").encode()
        with temporary() as tmp, patch.object(a3, "IDS", (13,)):
            root = Path(tmp)
            logs, archives = root / "logs", root / "archives"
            logs.mkdir()
            archives.mkdir()
            payload = pickle.dumps(source)
            (logs / (LOG+".pkl")).write_bytes(payload)
            entries = [("/".join((*a3.PREFIX, p)), p.encode())
                       for f in source for p in a3.camera_paths(LOG, f)]
            archive = archives / "openscene_sensor_trainval_camera_13.tgz"
            ArchiveTests.archive(archive, entries)
            images, stats, conflicts = a3.scan([archive])
            coverage, positions = a3.Coverage(images), []

            def observe(name, row, frames, t, breaks, valid, poses, selected):
                coverage(name, row, frames, t, breaks, valid, poses, selected)
                positions.extend(a4.select(frames, t, breaks, valid, poses, selected, name, SID, images))

            metadata = a2.audit(logs, raw, observe)
            digest = hashlib.sha256()
            for name, image in entries:
                digest.update(json.dumps(["/".join(Path(name).parts[-3:]), tables.sha(image)]).encode() + b"\n")
            points = {p["token"]: p for p in positions}
            donors = {p["token"] for p in positions if p["keep"]}
            groups = {SID: dict(role="bank", history=dict(synthetic="train"), flags=[], sources=[])}
            local = dict(
                archives=dict(archives=stats, conflicts=conflicts, logs=coverage.logs,
                              summary=dict(unique_unambiguous_paths=108)),
                inventory_sha256=digest.hexdigest(), points=points, donors=sorted(donors), groups=groups,
                historical_log_hashes={LOG: [tables.sha(payload)]}, hashes=dict(synthetic="0"*64),
                metadata=metadata, navtrain=raw.decode(), navtest=dict(tokens=[], prefixes=[]))
            original = build.require
            substituted_counts = {"Unexpected A5.4 camera count", "A3 coverage changed", "Unexpected A7 counts"}

            def synthetic_count_gate(ok, message):
                original(ok or message in substituted_counts, message)

            with patch.object(build, "require", side_effect=synthetic_count_gate), \
                    patch.object(build.gzip, "open", wraps=build.gzip.open) as compressed, \
                    patch.object(a2, "inspect_log", wraps=a2.inspect_log) as log_scan:
                result = build.build(local, logs, archives)
                self.assertEqual(compressed.call_count, 1)
                self.assertEqual(log_scan.call_count, 1)
            self.assertEqual(len(result["tables"]["inventory"]), 16)
            self.assertEqual(len(result["tables"]["bank_history"]), 4)
            self.assertEqual(result["report"]["coverage"]["matched_paths"], 108)
            self.assertEqual(result["report"]["coverage"]["triples"], 36)
            output = root / "output"
            output.mkdir()
            tables.persist(output, result["tables"], points, groups, donors, result["report"])
            tables.verify_saved(output, points, groups, donors)

    def test_offline_failures_are_separate(self):
        rows, points, groups, donors, source = fixture()
        point = points["token-010"]
        for field in ("ego2global_translation", "ego2global_rotation", "anns", "scene_token",
                      "lidar_path", "traffic_lights"):
            altered = copy.deepcopy(source)
            del altered[10][field]
            self.assertFalse(build.offline_check(altered, point)["passed"], field)
        self.assertTrue(rows["offline_checks"][0]["passed"])
        self.assertFalse(build.offline_check(source[:20], point)["passed"])
        self.assertEqual(set(rows["bank_frames"][0]), tables.FIELDS["bank_frames"])

    def test_all_window_ids_checked_against_navtest(self):
        rows, points, groups, donors, _ = fixture()
        metadata = dict(logs={LOG: dict(prefix=SID, first_us=0, last_us=17500000)})
        with self.assertRaisesRegex(ValueError, "NAVTEST"):
            build.boundary_diagnostics(metadata, groups, rows["inventory"], rows["frames"],
                                       dict(tokens=["token-000"], prefixes=[]))

    def test_python39_syntax_and_no_old_audit_edits_required(self):
        for name in ("catalog_build", "catalog_inputs", "catalog_run", "catalog_tables", "test_catalog"):
            ast.parse((HERE / (name+".py")).read_text(encoding="utf-8"), feature_version=(3, 9))


class ArchiveTests(unittest.TestCase):
    @staticmethod
    def archive(path, entries):
        with tarfile.open(path, "w:gz") as tar:
            for name, raw in entries:
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))

    def test_one_scan_exact_member_digest_and_duplicate_failure(self):
        with temporary() as tmp, patch.object(a3, "IDS", (13,)):
            root = Path(tmp)
            path = root / "openscene_sensor_trainval_camera_13.tgz"
            entries = [("./" + "/".join((*a3.PREFIX, LOG, cam, "0.jpg")), cam.encode())
                       for cam in a3.CAMERAS]
            self.archive(path, entries)
            images, stats, conflicts = a3.scan([path])
            accepted = dict(archives=stats, conflicts=conflicts, summary=dict(unique_unambiguous_paths=3))
            digest = hashlib.sha256()
            for name, payload in entries:
                key = "/".join(Path(name).parts[-3:])
                digest.update(json.dumps([key, tables.sha(payload)]).encode() + b"\n")
            actual, rows = build.scan_archives(root, accepted, digest.hexdigest())
            self.assertEqual(actual, images)
            self.assertEqual(rows[0]["member"], entries[0][0])
            self.assertEqual(rows[0]["size"], len(entries[0][1]))
            with self.assertRaisesRegex(ValueError, "digest"):
                build.scan_archives(root, accepted, "0"*64)
            self.archive(path, entries + entries[:1])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                build.scan_archives(root, accepted, digest.hexdigest())
            self.archive(path, entries)
            path.write_bytes(path.read_bytes()[:-6])
            with self.assertRaises((EOFError, OSError, tarfile.TarError)):
                build.scan_archives(root, accepted, digest.hexdigest())


if __name__ == "__main__":
    unittest.main()
