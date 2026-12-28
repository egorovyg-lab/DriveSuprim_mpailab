"""Synthetic engineering checks for the outcome-blind Veto diagnostic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.drivememdyn.veto import id_coverage as v


TOP = [(4, 1, 7, 9, 2), (3, 6, 5, 10, 8), (4, 7, 3, 8, 2),
       (4, 1, 7, 9, 2), (5, 10, 1, 2, 6)]


def example(i):
    token = f"{i:016x}"
    meta = dict(center_index=i, token=token, prefix="xxyzw"[i],
                command="left" if i == 4 else "forward", R256_pp=100, y=1)
    ids = list(range(100, 351)) + list(TOP[i])
    row = dict(token=token, absolute_ids=ids.copy(), command=meta["command"], oracle=1)
    paths = [[[k, 0, 0]] * 40 for k in ids]
    export = dict(token=token, candidate_ids=ids, selected_local=251, baseline_id=ids[251],
                  selection_scores=[0] * 251 + [5, 4, 3, 2, 1],
                  trajectories=paths, final_traj=paths[251])
    return meta, row, export


def ranks():
    # x cannot use x. The lone left-turn center has no eligible donor.
    offsets = np.array([0, 2, 4, 7, 10, 10], dtype=np.int64)
    ids = np.array([2, 3, 3, 2, 0, 1, 3, 1, 2, 0], dtype=np.int64)
    values = [.7, .7, .8, .6, .9, .8, .7, .9, .7, .5]
    return offsets, ids, np.array([[x, x, x] for x in values])


class CoverageTest(unittest.TestCase):
    def setUp(self):
        vocab = {}
        self.centers = [v.project(i, *example(i), vocab) for i in range(5)]

    def test_exact_counts_and_no_backfill(self):
        result = v.coverage(self.centers, *ranks())
        total, groups = result["all_centers"], result["by_prefix"]
        self.assertEqual((total["centers"], total["without_donor"]), (5, 1))
        self.assertEqual(groups["x"]["centers"], 2)
        self.assertEqual(groups["x"]["current"],
                         dict(rank1=1, rank2=0, rank3=1, rank4=0, rank5=1, any5=1,
                              all5=0, first_and_second=0, first_and_other=1, same_top1=1))
        self.assertEqual(groups["x"]["uniform_expected"]["any5"], 1 + .5)
        self.assertEqual(total["current"]["rank1"], 2)
        self.assertEqual(total["current"]["first_and_second"], 1)
        self.assertEqual(total["current"]["all5"], 0)
        self.assertFalse(any(groups["w"]["uniform_expected"].values()))
        # Equal weight per center, not per pair. Current is included in uniform.
        self.assertAlmostEqual(total["uniform_expected"]["rank1"], 1 + .5 + 2/3 + 2/3)
        self.assertAlmostEqual(total["uniform_expected"]["all5"], .5 + 1/3)
        self.assertAlmostEqual(total["uniform_expected"]["first_and_second"], .5 + 2/3 + 1/3)

    def test_stable_ties_and_label_independence(self):
        meta, row, export = example(0)
        meta.update(R256_pp=None, y=0)
        row.update(oracle=None, baseline=None)
        export["selection_scores"][-5:] = [5] * 5
        self.assertEqual(v.project(0, meta, row, export, {}), self.centers[0])
        export.update(selected_local=252, baseline_id=1, final_traj=export["trajectories"][252])
        with self.assertRaisesRegex(ValueError, "Top-1"):
            v.project(0, meta, row, export, {})

    def test_absolute_ids_not_export_slots(self):
        meta, row, export = example(0)
        for key in ("candidate_ids", "selection_scores", "trajectories"):
            export[key].reverse()
        row["absolute_ids"].reverse()
        export["selected_local"] = 4
        self.assertEqual(v.project(0, meta, row, export, {}), self.centers[0])
        row["absolute_ids"].reverse()
        with self.assertRaises(ValueError):
            v.project(0, meta, row, export, {})

    def test_donor_rank_256_and_center_tie_at_five(self):
        meta, row, export = example(1)
        export["candidate_ids"][0] = row["absolute_ids"][0] = 4
        export["trajectories"][0] = [[4, 0, 0]] * 40
        export["selection_scores"][0] = -1
        self.centers[1] = v.project(1, meta, row, export, {})
        self.assertNotIn(4, self.centers[1].top)
        z = v.coverage(self.centers, *ranks())["by_prefix"]["z"]["current"]
        self.assertEqual((z["rank1"], z["first_and_other"], z["same_top1"]), (1, 0, 0))
        meta, row, export = example(0)
        export["selection_scores"][0] = 1
        self.assertEqual(v.project(0, meta, row, export, {}).top, (4, 1, 7, 9, 100))

    def test_invalid_export(self):
        for key, bad in (("candidate_ids", 101), ("candidate_ids", 8192),
                         ("candidate_ids", False), ("selection_scores", float("nan")),
                         ("selection_scores", True)):
            meta, row, export = example(0)
            export[key][0] = bad
            row["absolute_ids"] = export["candidate_ids"]
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                v.project(0, meta, row, export, {})
        for key, bad in (("token", "b"), ("baseline_id", 9), ("selected_local", -1)):
            meta, row, export = example(0)
            export[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.project(0, meta, row, export, {})

    def test_changed_trajectory_for_reused_id(self):
        vocab = {}
        v.project(0, *example(0), vocab)
        meta, row, export = example(1)
        export["trajectories"][0][1] = [10, 0, 0]
        with self.assertRaisesRegex(ValueError, "same ID"):
            v.project(1, meta, row, export, vocab)

    def test_no_coordinate_coercion(self):
        for value in ("0", False, float("inf")):
            meta, row, export = example(1)
            export["trajectories"][0][0] = [100, 0, value]
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "poses"):
                v.project(1, meta, row, export, {})

    def test_reject_label_paths_before_reading(self):
        token = "a" * 16
        for origin, root in v.EXPORT_ROOTS.items():
            path = v.s1.ROOT / root
            if origin == "a8":
                key, path = "export", path.parent / "scores" / (token + ".json")
            else:
                key, path = "score/export.json", path / token / ("1" * 32) / "episode.json"
            row = dict(origin=origin, token=token, files={key: dict(path=str(path), sha256="")})
            with self.subTest(origin=origin), patch.object(v.s1, "read") as read:
                with self.assertRaisesRegex(ValueError, "export path"):
                    v._export(row)
                read.assert_not_called()

    def test_rank_integrity(self):
        for ids in ([0, 3], [1, 3], [2, 4], [2, 2], [3, 2], [-1, 2]):
            offsets, donors, scores = ranks()
            donors[:2] = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                v.coverage(self.centers, offsets, donors, scores)
        for target, loc, value in ((0, 2, 1), (2, (0, 2), .9), (2, 1, .95),
                                   (2, 2, float("inf"))):
            arrays = ranks()
            arrays[target][loc] = value
            with self.subTest(loc=loc), self.assertRaises(ValueError):
                v.coverage(self.centers, *arrays)
        with self.assertRaises(ValueError):
            v.coverage(self.centers[::-1], *ranks())

    def test_synthetic_pinned_inputs_without_score_files(self):
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp).resolve()
            rows, centers = [], []
            for i, origin in enumerate(("a8", "pilot", "remaining", "a8", "remaining")):
                meta, row, export = example(i)
                centers.append(json.dumps(meta))
                folder = root / v.EXPORT_ROOTS[origin]
                token = row["token"]
                file = (folder / (token + ".json") if origin == "a8"
                        else folder / token / ("1" * 32) / "export.json")
                file.parent.mkdir(parents=True, exist_ok=True)
                raw = json.dumps(export).encode()
                file.write_bytes(raw)
                name = "export" if origin == "a8" else "score/export.json"
                row.update(origin=origin, files={name: dict(path=str(file), sha256=v.s1.digest(raw))})
                rows.append(row)
            (root / "centers.jsonl").write_text("\n".join(centers), encoding="utf-8")
            run = dict(revision=v.RANK_REV, dirty=False, exit_status=0, job_id=367493)
            (root / "execution.json").write_text(json.dumps(run), encoding="utf-8")
            for name, array in zip(("offsets", "donors", "scores"), ranks()):
                np.save(root / f"full-current-{name}.npy", array, allow_pickle=False)
            marker = dict(status="PASS", schema="h1.1-full-ranking-descriptive-v1",
                          query_authorized=False,
                          artifacts={p.name: v.s1.digest(p.read_bytes()) for p in root.iterdir()
                                     if p.is_file()})
            data = json.dumps(marker).encode()
            (root / "verified.json").write_bytes(data)
            with patch.object(v.s1, "bank", return_value=rows), patch.object(v.s1, "ROOT", root), \
                    patch.multiple(v, RANK_DIR=root, RANK_PIN=v.s1.digest(data), SIZE=(5, 4, 10)):
                self.assertEqual(v.census()["all_centers"]["current"]["rank1"], 2)
                for path in (root / "verified.json", root / "full-current-donors.npy", file):
                    raw = path.read_bytes()
                    path.write_bytes(raw + b" ")
                    with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "SHA"):
                        v.census()
                    path.write_bytes(raw)
