"""Synthetic engineering evidence only: no cluster, network, model or NAVSIM."""
import ast
import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import a9_replay as replay
from a8_contract import TOKENS, assemble
from catalog_tables import canonical, sha
from test_a8 import pool, projection, row


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.package = self.root / "package"
        self.package.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        self.context = dict(files={}, request=dict(episodes=[], environment=dict(logs={})),
                            protocol=dict(settings={"human_penalty_filter": True}),
                            pools={}, references={}, logs=[])
        for n, token in enumerate(sorted(TOKENS)):
            episode = projection(token, n)
            episode["point"]["keep"] = True
            self.context["request"]["episodes"].append(episode)
            log = episode["point"]["log"]
            name = "offline_only/trainval/" + log + ".pkl"
            self.put(name, b"opaque authorized log; not a pickle")
            self.context["logs"].append(name)
            self.context["request"]["environment"]["logs"][log] = self.context["files"][name]["sha256"]
            p = pool(token)
            # Nontrivial absolute IDs and different rank order.
            p["candidate_ids"] = [8191-i for i in range(256)]
            p["baseline_id"] = p["candidate_ids"][7]
            forward = {p["candidate_ids"][i]: row(i) for i in range(256)}
            scores = dict(forward={str(k): v for k, v in forward.items()},
                          reverse={str(k): v for k, v in reversed(list(forward.items()))},
                          baseline=row(7), baseline_repeat=row(7))
            result = assemble(p, forward, forward, row(7))
            saved = dict(p, **result, scope=replay.SCOPE, query_authorized=False,
                         log_name=log, session_id=episode["history"]["session_id"],
                         timestamp_us=episode["point"]["time_us"], map_name="map",
                         log_sha256=self.context["files"][name]["sha256"])
            self.context["pools"][token] = p
            self.context["references"][token] = (scores, saved)
        self.protocol_pin = sha(canonical(self.context["protocol"]) + b"\n")
        self.patcher = patch.object(replay, "PROTOCOL", self.protocol_pin)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.calls = []
        self.builds = []

    def put(self, name, raw):
        path = self.package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.context["files"][name] = dict(size=len(raw), sha256=sha(raw))

    def build(self, out, identity, raw, index):
        self.assertIn(identity["token"], TOKENS)
        self.assertEqual(raw, b"opaque authorized log; not a pickle")
        self.assertEqual(index, 10)
        path = out / "offline_only" / identity["token"] / "metric_cache.pkl"
        path.parent.mkdir(parents=True)
        data = identity["token"].encode()
        path.write_bytes(data)
        self.builds.append(identity)
        return path, data, {"processor_seconds": 0.}

    def probe(self, data, poses):
        self.calls.append((data.decode(), int(poses[0][0])))
        return row(int(poses[0][0]))

    def run_replay(self):
        with redirect_stdout(io.StringIO()):
            replay.replay(self.out, self.package, self.context, self.build, self.probe)

    def test_complete_replay_roundtrip_and_publication(self):
        self.run_replay()
        report = replay.verify_written(self.out, self.context)
        self.assertEqual((len(self.builds), len(self.calls), report["unique_pairs"]), (4, 2056, 1024))
        for n in range(4):
            self.assertEqual([x[1] for x in self.calls[n*514:(n+1)*514]],
                             [7] + list(range(256)) + list(range(255, -1, -1)) + [7])
        with redirect_stdout(io.StringIO()) as output:
            replay.publish(self.out, self.context)
        self.assertIn("A9.4.2 CPU REPLAY PASS", output.getvalue())
        marker = replay.read_json(self.out / "verified.json")
        self.assertEqual(marker["status"], "PASS")
        self.assertEqual(replay.read_json(self.out / "report.json"), report)
        for name, pin in marker["artifacts"].items():
            self.assertEqual(replay.digest(self.out / name), pin)

    def test_corrupt_log_stops_before_build_or_probe(self):
        path = self.package / self.context["logs"][0]
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Changed package"):
            self.run_replay()
        self.assertFalse(self.calls or self.builds)
        self.assertFalse((self.out / "verified.json").exists())

    def test_unapproved_log_stops_before_build(self):
        self.context["logs"] = []
        with self.assertRaisesRegex(ValueError, "not authorized"):
            self.run_replay()
        self.assertFalse(self.builds)

    def test_interrupt_never_passes_or_overwrites(self):
        def interrupted(data, poses):
            if len(self.calls) == 17:
                raise RuntimeError("controlled interrupt")
            return self.probe(data, poses)
        with self.assertRaisesRegex(RuntimeError, "interrupt"), redirect_stdout(io.StringIO()):
            replay.replay(self.out, self.package, self.context, self.build, interrupted)
        self.assertFalse((self.out / "verified.json").exists())
        with self.assertRaises(FileExistsError):
            self.run_replay()
        with self.assertRaises(ValueError):
            replay.verify_written(self.out, self.context)

    def test_saved_artifact_failures(self):
        self.run_replay()
        token = sorted(TOKENS)[0]
        for name, mode in (("calls.jsonl", "truncate"), ("calls.jsonl", "order"),
                           ("scores/" + token + ".json", "metric"),
                           ("episodes/" + token + ".json", "regret"),
                           ("exports/" + token + ".json", "plan"),
                           ("episodes/" + token + ".json", "provenance")):
            path = self.out / name
            original = path.read_bytes()
            if mode == "truncate":
                changed = b"\n".join(original.splitlines()[:-1]) + b"\n"
            elif mode == "order":
                lines = original.splitlines()
                lines[1], lines[2] = lines[2], lines[1]
                changed = b"\n".join(lines) + b"\n"
            else:
                value = json.loads(original)
                if mode == "metric":
                    value["reverse"][str(self.context["pools"][token]["baseline_id"])]["pdm_score"] = 0.
                elif mode == "regret":
                    value["oracle"]["regret"] = 0.01
                elif mode == "provenance":
                    value["log_name"] = "unauthorized"
                else:
                    value["trajectories"][0][0][0] += 1.
                changed = canonical(value) + b"\n"
            path.write_bytes(changed)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                replay.publish(self.out, self.context)
            self.assertFalse((self.out / "verified.json").exists())
            path.write_bytes(original)
        cache = next((self.out / "offline_only").rglob("metric_cache.pkl"))
        cache.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "cache"):
            replay.verify_written(self.out, self.context)

    def test_astra_tolerance_safety_and_ids(self):
        token = sorted(TOKENS)[0]
        p = self.context["pools"][token]
        scores, episode = self.context["references"][token]
        altered = copy.deepcopy(scores)
        key = str(p["candidate_ids"][8])
        for direction in ("forward", "reverse"):
            altered[direction][key]["pdm_score"] = scores[direction][key]["pdm_score"] + 9e-9
        replay.compare_astra(p, altered, scores, episode)
        for direction in ("forward", "reverse"):
            altered[direction][key]["pdm_score"] = scores[direction][key]["pdm_score"] + 11e-9
        with self.assertRaisesRegex(ValueError, "mismatch"):
            replay.compare_astra(p, altered, scores, episode)
        altered = copy.deepcopy(scores)
        for direction in ("forward", "reverse"):
            altered[direction][key][replay.SAFETY[0]] = scores[direction][key][replay.SAFETY[0]] - 1e-12
        with self.assertRaisesRegex(ValueError, "admissibility"):
            replay.compare_astra(p, altered, scores, episode)
        altered = copy.deepcopy(scores)
        for direction in ("forward", "reverse"):
            altered[direction]["0"] = altered[direction].pop(key)
        with self.assertRaises(ValueError):
            replay.compare_astra(p, altered, scores, episode)

    def test_package_metadata_refused_before_any_pickle(self):
        with patch.object(replay.transfer, "metadata", side_effect=ValueError("pin mismatch")), \
                patch("pickle.loads", side_effect=AssertionError("must not deserialize")) as loads:
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                replay.package_context(self.package)
            loads.assert_not_called()

    def test_source_reference_pair_maps_and_path_failures(self):
        for name in ("../x", "/x", "a//b", "a\\b", "./x", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                replay.relative(name)
        expected = {}
        for name, pin in zip(replay.pre.R34_FILES, replay.pre.DIAGNOSTIC):
            expected[name] = pin
        context = dict(request=dict(expected=expected, environment=dict(
            observed=dict(r34_source_profile="unrecognized"))))
        with self.assertRaisesRegex(ValueError, "profile"):
            replay.source_pins(self.root, context)
        context["request"]["environment"]["observed"]["r34_source_profile"] = "astra_diagnostic_export_off"
        with self.assertRaises((ValueError, FileNotFoundError)):
            replay.source_pins(self.root, context)

    def test_pinned_package_provenance_roundtrip_and_refusals(self):
        context = copy.deepcopy(self.context)
        request = context["request"]
        frozen = sorted(TOKENS | {"pending%04d" % i for i in range(1176)})
        request["selection"] = dict(pool=frozen, pilot=[e["point"] for e in request["episodes"]])
        request["environment"]["observed"] = dict(r34_source_profile="astra_diagnostic_export_off")
        request["expected"] = dict(zip(replay.pre.R34_FILES, replay.pre.DIAGNOSTIC))
        selection_pin = sha(canonical(request["selection"]) + b"\n")
        environment_pin = sha(canonical(request["environment"]) + b"\n")
        histories = [e["history"] for e in request["episodes"]]
        histories += [dict(token=t) for t in frozen if t not in TOKENS]
        self.put("inputs/a7/bank_history.jsonl", b"".join(canonical(h) + b"\n" for h in histories))
        self.put("control/assignment.json", canonical(dict(
            pool=frozen, pilot=sorted(TOKENS), pending=sorted(set(frozen)-TOKENS),
            query_authorized=False, selection_sha256=selection_pin)) + b"\n")
        self.put("control/provenance.json", canonical(dict(log_sha256={
            Path(n).name: self.context["files"][n]["sha256"] for n in self.context["logs"]})) + b"\n")
        self.put("a8_reference/request.json", canonical(request) + b"\n")
        self.put("a8_reference/protocol.json", canonical(context["protocol"]) + b"\n")
        self.put("a8_reference/execution.json", canonical(dict(
            revision=replay.A8_REVISION, dirty=False, exit_status=0)) + b"\n")
        self.put("a8_reference/inference.json", b"{}\n")
        self.put("a8_reference/score_complete.json", canonical(dict(
            calls=2056, episodes=4, links=1024, protocol_id=self.protocol_pin)) + b"\n")
        for token in sorted(TOKENS):
            scores, episode = context["references"][token]
            episode.update(protocol_id=self.protocol_pin,
                           model_id=self.context["files"]["a8_reference/inference.json"]["sha256"])
            for folder, value in (("exports", context["pools"][token]), ("scores", scores), ("episodes", episode)):
                self.put("a8_reference/" + folder + "/" + token + ".json", canonical(value) + b"\n")
        marker = dict(query_authorized=False, unique_links=1024, selection_sha256=selection_pin,
                      environment_sha256=environment_pin, summary=dict.fromkeys(TOKENS, {}),
                      artifacts={n[len("a8_reference/"):]: r["sha256"]
                                 for n, r in self.context["files"].items() if n.startswith("a8_reference/")})
        self.put("a8_reference/verified.json", canonical(marker) + b"\n")
        marker_pin = self.context["files"]["a8_reference/verified.json"]["sha256"]
        # Pin the complete synthetic package through the REAL transfer metadata/verify path.
        index_raw = canonical(dict(files=self.context["files"])) + b"\n"
        (self.package / "index.json").write_bytes(index_raw)
        index_pin = sha(index_raw)
        transfer_marker = canonical(dict(status="PASS", query_authorized=False,
                                        index_sha256=index_pin, files=len(self.context["files"]))) + b"\n"
        (self.package / "verified.json").write_bytes(transfer_marker)
        with ExitStack() as stack:
            for owner, key, value in (
                    (replay.pre, "SELECTION", selection_pin), (replay, "ENVIRONMENT_SHA", environment_pin),
                    (replay, "A8_MARKER", marker_pin), (replay.transfer, "INDEX", index_pin),
                    (replay.transfer, "MARKER", sha(transfer_marker)),
                    (replay.transfer, "META", {"index.json": index_pin, "verified.json": sha(transfer_marker)}),
                    (replay.transfer, "COUNT", len(self.context["files"])),
                    (replay.transfer, "SIZE", sum(r["size"] for r in self.context["files"].values()))):
                stack.enter_context(patch.object(owner, key, value))
            stack.enter_context(patch("pickle.loads", side_effect=AssertionError("not allowed in verification")))
            checked = replay.package_context(self.package)
            self.assertEqual(checked["pools"], self.context["pools"])
            self.assertEqual(checked["logs"], sorted(self.context["logs"]))
            # Wrong source pin is rejected before use even when the JSON parses.
            with patch.object(replay, "A8_MARKER", "0"*64), self.assertRaisesRegex(ValueError, "marker"):
                replay.package_context(self.package)
            path = self.package / self.context["logs"][0]
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                replay.package_context(self.package)

    def test_map_hashes_and_unsafe_import_refused(self):
        maps = self.root / "maps"
        maps.mkdir()
        observed = dict(maps={}, hashes={})
        manifest = maps / "nuplan-maps-v1.0.json"
        manifest.write_bytes(b"synthetic manifest")
        observed["hashes"]["map_manifest"] = sha(manifest.read_bytes())
        for i in range(4):
            city = "city%d" % i
            path = maps / city / "v1/map.gpkg"
            path.parent.mkdir(parents=True)
            path.write_bytes(city.encode())
            observed["maps"][city] = "/workspace/dataset/maps/" + city + "/v1/map.gpkg"
            observed["hashes"][city] = sha(path.read_bytes())
        context = dict(request=dict(environment=dict(observed=observed)))
        self.assertEqual(len(replay.map_pins(maps, context)), 5)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Map pin"):
            replay.map_pins(maps, context)
        import types
        external = self.root / "external.py"
        external.write_bytes(b"# external")
        module = types.ModuleType("navsim.synthetic_untrusted")
        module.__file__ = str(external)
        with patch.dict(replay.sys.modules, {module.__name__: module}):
            with self.assertRaisesRegex(ValueError, "outside"):
                replay.loaded_sources(self.root, {})

    def test_python39_syntax_and_cpu_launcher(self):
        source = Path(replay.__file__).parent
        for name in ("a9_replay.py", "test_a9_replay.py"):
            ast.parse((source / name).read_text(encoding="utf-8"), feature_version=(3, 9))
        text = (source / "run_a9_replay.sbatch").read_text()
        self.assertNotIn("--gres=gpu", text)
        self.assertNotIn("--nodelist", text)
        self.assertNotIn("\\\n", text)
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', text)


if __name__ == "__main__":
    unittest.main()
