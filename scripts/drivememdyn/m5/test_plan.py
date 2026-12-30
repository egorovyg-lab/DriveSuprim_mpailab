"""Synthetic planning checks. No GPU, scorer, outcome or server access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.drivememdyn import solution_space as s1
from scripts.drivememdyn.m5 import plan as m


class PlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        for ctx in (patch.object(m.old, "PACK", root / "pack"),
                    patch.object(m.e10, "RUNTIME", root)):
            ctx.start()
            self.addCleanup(ctx.stop)
        tokens = sorted(m.A8) + [f"f{i:015x}" for i in range(1176)]
        self.centers, self.rows = [], []
        for i, t in enumerate(tokens):
            c = dict(token=t, command="left", prefix=f"drive{i%29}")
            self.centers.append(c)
            if i < 4:
                origin = "a8"
                path = root / "pack/a8_reference/exports" / (t + ".json")
                files = {"export": dict(path=str(path), sha256="a"*64)}
            else:
                origin = "pilot" if i < 16 else "remaining"
                path = root / m.NATIVE[origin] / "attempts/infer" / t / "x/export.json"
                files = {"infer/export.json": dict(path=str(path), sha256="b"*64),
                         "score/export.json": dict(sha256="b"*64)}
            files.update(scores=object(), episode=object())
            self.rows.append(dict(c, origin=origin, files=files, baseline=object()))
        # A8 as center and first donor; two native centers share the same A8 donor.
        self.pools = [[(i+1) % 1180] for i in range(1180)]
        self.pools[8] = self.pools[37] = [0, 9]

    def schedule(self):
        return m.schedule(self.centers, self.rows, self.pools)

    def test_population_roles_sources_and_anchor(self):
        refs = [dict(self.centers[i], center_row=i, origin="pilot",
                     export=self.rows[i]["files"]["infer/export.json"]) for i in range(4, 8)]
        pins = dict(m.replay.PINS)
        pilot = dict(episodes=refs, pairs=[[0, 1], [2, 3]],
                     **{k+"_sha256": pins[k] for k in ("h1", "current", "a97", "index")})
        path = self.root / "plan.json"
        pins["plan"] = s1.save(path, pilot)
        with patch.multiple(m.replay, PINS=pins, PLAN=path), \
                patch.object(m.replay, "catalog", return_value=self.rows), \
                patch.object(m.e10, "cache", return_value=(None, dict(centers=self.centers), None)), \
                patch.object(m.old, "rankings", return_value=self.pools):
            plan = m.build()
            self.pools[4] = [7, 5]
            with self.assertRaisesRegex(ValueError, "B1 pair drift"):
                m.build()
        self.assertEqual(len(plan["folds"]), 29)
        self.assertEqual(sorted(i for f in plan["folds"] for i in f["test_rows"]), list(range(1180)))
        self.assertNotIn("scores", json.dumps(plan))
        self.assertEqual(plan["first"][3], 4)
        self.assertEqual(plan["first"][8], 0)
        self.assertEqual(plan["first"][37], 0)
        for fold in plan["folds"]:
            test = [i for i, c in enumerate(self.centers) if c["prefix"] == fold["prefix"]]
            self.assertEqual(fold["test_rows"], test)
            self.assertEqual(fold["donor_rows"], sorted({plan["first"][i] for i in test}))
            self.assertTrue(set(test).isdisjoint(fold["donor_rows"]))

    def test_no_backfill_or_origin_substitution(self):
        for invalid in ([], [8, 9], [37, 9], [-1, 9], [1180, 9]):
            self.pools[8] = invalid
            with self.assertRaises(ValueError):
                self.schedule()
        self.pools[8] = [0, 9]
        self.centers[8]["command"] = self.rows[8]["command"] = "right"
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            self.schedule()
        with self.assertRaisesRegex(ValueError, "A8 assignment"):
            m.export_ref(dict(self.rows[0], origin="pilot"))
        with self.assertRaisesRegex(ValueError, "path"):
            m.export_ref(dict(self.rows[0], files=self.rows[1]["files"]))
        self.rows[4]["files"]["score/export.json"]["sha256"] = "c"*64
        with self.assertRaisesRegex(ValueError, "copies"):
            m.export_ref(self.rows[4])

    def test_pinned_exports_both_formats(self):
        ids = list(range(510, -1, -2))
        paths = [[[float(i), 0., 0.]]*40 for i in ids]
        episodes = self.schedule()["episodes"]
        for i in (0, 4, 16):
            ep = episodes[i]
            raw = dict(token=ep["token"], candidate_ids=ids, trajectories=paths,
                       selected_local=1, baseline_id=508, final_traj=paths[1], use_imi=True,
                       selection_scores=[1., 2.] + [0.]*254,
                       logits={k: [0.]*256 for k in (*m.h3.HEADS, "imi")})
            path = Path(ep["export"]["path"])
            path.parent.mkdir(parents=True)
            flags = {k: True for k in m.A8_FLAGS} if not i else {}
            pin = s1.save(path, dict(raw, **flags))
            ep["export"]["sha256"] = pin
            self.assertEqual(m.load_export(ep), raw)
            with self.assertRaisesRegex(ValueError, "provenance"):
                m.load_export(dict(ep, origin="pilot" if not i else "a8"))
            if ep["origin"] == "a8":
                # Valid new digest: reject the content itself, not just an old pin.
                for key, reason in (("teacher_input_parity", "provenance"),
                                    ("teacher_final_traj_parity", "provenance"),
                                    ("trajectories", "trajectories"), ("final_traj", "trajectories"),
                                    ("logits", "heads")):
                    with self.subTest(field=key), self.assertRaisesRegex(ValueError, reason):
                        bad = json.loads(json.dumps(dict(raw, **flags)))
                        if key in flags:
                            bad[key] = False
                        elif key == "logits":
                            bad[key]["imi"][0] = False
                        elif key == "trajectories":
                            bad[key][0][0][1] = False
                        else:
                            bad[key][0][1] = False
                        data = json.dumps(bad).encode()
                        path.write_bytes(data)
                        ep["export"]["sha256"] = s1.digest(data)
                        m.load_export(ep)
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                m.load_export(ep)
