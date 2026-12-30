"""Synthetic, disk-backed two-pair replay. No production files or model calls."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.h2 import e10
from scripts.drivememdyn.h3 import selector as h3
from scripts.drivememdyn.mvp import replay, run


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    return s1.save(path, data)


def scene(root, i, center):
    token = center["token"]
    ids = list(range(255 + i*500, i*500 - 1, -1))
    paths = [[[float(x), float(i), 0.]] * 40 for x in [2, 1] + [0]*254]
    b = 1 if i % 2 else 2
    order = [1., 1.] + [0.]*254
    order[b] = 2.
    pool = dict(token=token, candidate_ids=ids, baseline_id=ids[b], selected_local=b,
                trajectories=paths, final_traj=paths[b], selection_scores=order,
                logits={k: [0.]*256 for k in h3.HEADS})
    base = root / "bank" / "attempts"
    path = base / "infer" / token / "test" / "export.json"
    export = dict(path=str(path), sha256=save(path, pool))
    # Donor 1 prefers the second eligible action, also its own native choice.
    pdm = [[.2, .8, .5], [.5, .9, .5], [.3, .7, .5], [.6, .6, .6]][i]
    values = {str(k): dict(pdm_score=v, **{name: 1. for name in h3.HEADS})
              for k, v in zip(ids, pdm + [.5]*253)}
    baseline = values[str(ids[b])]
    scores = dict(forward=values, reverse=values, baseline=baseline, baseline_repeat=baseline)
    path = base / "score" / token / "test" / "scores.json"
    ref = dict(path=str(path), sha256=save(path, scores))
    files = {"score/scores.json": ref, "infer/export.json": export, "score/export.json": export}
    row = dict(token=token, command="left", origin="remaining", protocol="fixed", files=files,
               baseline=.123, oracle=1, R=.877)
    ep = dict(center, center_row=i, origin=row["origin"], candidate_ids=ids,
              baseline_id=ids[b], export=export)
    return ep, row


def pair(q, d):
    rows = []
    for k, other in zip(q["candidate_ids"], d["candidate_ids"]):
        choices = {name: dict(donor_id=other, tied=False, cosine=.8, gap=.1) for name in replay.COMBOS}
        rows.append(dict(current_id=k, choices=choices, stable=True, any_tie=False))
    return dict(current=q["token"], donor=d["token"], baseline_id=q["baseline_id"], rows=rows)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        folders = dict(RUNTIME=root, PLAN=root/"plan.json", STABILITY=root/"stability.json",
                       H31=root/"h31", PINS=dict(replay.PINS))
        for ctx in (patch.multiple(replay, **folders), patch.object(s1, "SOURCE", root/"a97"),
                    patch.object(run, "RUNTIME", root)):
            ctx.start()
            self.addCleanup(ctx.stop)
        centers = self.centers = [dict(token=f"{i:016x}", command="left", prefix=str(i % 29))
                                  for i in range(1180)]
        cache = patch.object(e10, "cache", return_value=(None, dict(centers=centers), None))
        cache.start()
        self.addCleanup(cache.stop)
        eps, rows = zip(*(scene(root, i, centers[i]) for i in range(4)))
        self.eps = eps
        pins = replay.PINS
        index = dict(query_authorized=False, rows=list(rows) + [rows[-1]]*1176)
        pins["index"] = save(s1.SOURCE/"index.json", index)
        seal = dict(status="PASS", query_authorized=False, artifacts={"index.json": pins["index"]})
        pins["a97"] = save(s1.SOURCE/"verified.json", seal)
        plan = dict(episodes=eps, pairs=[[0, 1], [2, 3]],
                    **{k+"_sha256": pins[k] for k in ("h1", "current", "a97", "index")})
        pins["plan"] = save(replay.PLAN, plan)
        self.pairs = [pair(eps[i], eps[i+1]) for i in (0, 2)]
        identity = dict(job="382847", plan_sha256=pins["plan"], dirty=False,
                        revision="0b5de12e5d7393ed6d49b7382bdc53bf0be34c1e")
        pins["stability"] = save(replay.STABILITY, dict(
            schema="core-b1-stability-v1", identity=identity, query_authorized=False, same_inputs=True,
            heads_exact=72, matching=dict(total=512, stable_untied=512, pairs=self.pairs)))
        folds = []
        for i in range(29):
            test = list(range(i, 1180, 29))
            slopes = [[0.]*6 for _ in h3.FEATURES]
            slopes[h3.FEATURES.index("mean_dx")][0] = 1. if i in (0, 2) else -1.
            folds.append(dict(test_rows=test, train_centers=1180-len(test), slopes=slopes))
        controls = [None]*1180
        for i in (0, 2):
            controls[i] = dict(baseline=eps[i]["baseline_id"], eligible=2,
                               no_memory=eps[i]["candidate_ids"][0])
        self.trained = dict(folds=folds, rows=controls, features=h3.FEATURES,
                            targets=h3.TARGETS, penalty=h3.PENALTY)
        pins["weights"] = save(replay.H31/"decisions.json", self.trained)
        pins["h31"] = save(replay.H31/"verified.json", dict(
            seal, job="381722", artifacts={"decisions.json": pins["weights"]}))

    def test_end_to_end_and_freeze_order(self):
        events = []
        original = replay.read

        def guarded(path, *args):
            if path.name == "scores.json":
                i = int(path.parent.parent.name, 16)
                events.append(i)
                if i in (0, 2):
                    out, = self.root.glob("core-mvp01-*")
                    self.assertEqual(len(json.loads((out/"decisions.json").read_bytes())["rows"]), 2)
            return original(path, *args)

        env = dict(SLURM_JOB_ID="77", MVP_REV="a"*40, MVP_AUDIT_OK="yes", SLURM_NNODES="1",
                   SLURM_NTASKS="1", SLURM_CPUS_PER_TASK="1", CUDA_VISIBLE_DEVICES="")
        with patch.dict(os.environ, env, clear=True), patch.object(run.io, "check_revision"), \
                patch.object(replay, "read", guarded), patch.object(h3, "fit", side_effect=AssertionError):
            run.main()
        self.assertEqual(events, [1, 3, 0, 2])
        out, = self.root.glob("core-mvp01-*")
        pins = json.loads((out/"verified.json").read_bytes())["artifacts"]
        files = {k: e10.read(out/k, v) for k, v in pins.items()}
        report = files["report.json"]
        self.assertEqual(report["decisions_sha256"], pins["decisions.json"])
        a, b = files["decisions.json"]["rows"]
        self.assertEqual((a["baseline"], a["no_memory"], a["mvp"]), (253, 255, 254))
        self.assertEqual((b["baseline"], b["no_memory"], b["mvp"]), (1253, 1255, 1253))
        self.assertEqual((a["reason"], b["reason"]), ("switch", "no_supported"))
        self.assertEqual(a["final_traj"][0], [1., 0., 0.])
        self.assertEqual(b["baseline_traj"], b["final_traj"])
        self.assertEqual(report["changed_vs_no_memory"], 2)
        self.assertEqual(report["summary"]["no_memory"]["loss"], 2)
        self.assertEqual(report["summary"]["mvp"]["win"], 1)
        self.assertAlmostEqual(report["summary"]["mvp"]["gain_pp"], 15.)
        self.assertAlmostEqual(report["mvp_minus_no_memory_pp"], 40.)

    def test_bad_current_scores_stop_only_after_freeze(self):
        cases = replay.prepare()
        Path(cases[0]["q"]["scores"]["path"]).write_bytes(b"corrupt")
        out = self.root/"partial"
        out.mkdir()
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            run.execute(out, cases)
        self.assertEqual([p.name for p in out.iterdir()], ["decisions.json"])

    def test_no_control_drift_or_donor_corruption(self):
        cases = replay.prepare()
        cases[1]["control"]["eligible"] += 1
        with self.assertRaisesRegex(ValueError, "control mismatch"):
            run.freeze(cases)
        Path(cases[0]["d"]["scores"]["path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            run.freeze(cases)

    def test_full_prefix_and_crossed_assignments(self):
        q, d = self.eps[:2]
        self.trained["folds"][0]["test_rows"].pop()
        with self.assertRaisesRegex(ValueError, "held-out"):
            replay.predict(q, self.centers, self.trained)
        with self.assertRaisesRegex(ValueError, "pair identity"):
            replay.assignments(self.pairs[0], q, dict(d, prefix=q["prefix"]))
        self.pairs[0]["rows"][5]["choices"]["Q2D1"]["donor_id"] = d["candidate_ids"][6]
        with self.assertRaisesRegex(ValueError, "assignment"):
            replay.assignments(self.pairs[0], q, d)

    def test_metadata_projection_and_plan_pin(self):
        self.assertEqual(set(replay.catalog()[0]), {"token", "command", "origin", "protocol", "files"})
        replay.PLAN.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            replay.prepare()
