"""Synthetic pinned exports and scores only. Never open the server bank."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.drivememdyn.veto import confirmation
from scripts.drivememdyn.veto import pair_bank as bank
from scripts.drivememdyn.veto import risk_transfer as risk
from scripts.drivememdyn.veto.test_id_coverage import example, ranks
from scripts.drivememdyn.veto.test_pair_transfer import metrics, SAFETY


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return dict(path=str(path), sha256=bank.s1.digest(raw))


class BankTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.rows, self.centers, self.refs = [], [], []
        self.arrays = ranks()
        self.read_bank, self.inputs = bank.s1.bank, bank.ids._inputs
        # Substitute the five-center ID fixture and the already pinned index.
        # Exercise real export and score path checks, SHA checks and rank validation.
        for change in (patch.multiple(bank.s1, ROOT=root, SOURCE=root,
                                      COHORTS=dict(good=2, fixed=3, legacy=2)),
                       patch.object(bank.s1, "bank", return_value=self.rows),
                       patch.object(bank.ids, "_inputs", return_value=(self.centers, self.arrays)),
                       patch.object(bank.ids, "SIZE", (5, 4, 10)),
                       patch.object(bank, "SUPPORTED", 1)):
            change.start()
            self.addCleanup(change.stop)

        vocabulary = {}
        for i, origin in enumerate(("a8", "pilot", "remaining", "a8", "remaining")):
            meta, row, export = example(i)
            token = row["token"]
            folder = root / bank.ids.EXPORT_ROOTS[origin]
            if origin == "a8":
                ep, sp = folder / (token + ".json"), folder.parent / "scores" / (token + ".json")
                ek, sk = "export", "scores"
            else:
                attempt = folder / token / ("1" * 32)
                ep, sp = attempt / "export.json", attempt / "scores.json"
                ek, sk = "score/export.json", "score/scores.json"
            f = {str(k): metrics(.25) for k in row["absolute_ids"]}
            # Only center 2 has support: pair (4,7), first donor 0, matched {0,3}.
            if i in (0, 2, 3):
                f["4"], f["7"] = (metrics(.25), metrics(.75)) if i == 0 else (metrics(.95), metrics(.7))
            f["100"] = metrics(1, **{SAFETY[-1]: 0})  # best, but not safe relative to baseline
            base = f[str(export["baseline_id"])]
            q = base["pdm_score"]
            safe = .95 if i in (2, 3) else .75 if i == 0 else .25
            sc = dict(forward=f, reverse=dict(reversed(list(f.items()))),
                      baseline=base, baseline_repeat=base)
            ref = save(sp, sc)
            row.update(origin=origin, files={ek: save(ep, export), sk: ref}, baseline=q, R=1-q,
                       safe_oracle=safe, R_safe=safe-q, protocol="legacy" if origin == "a8" else "fixed",
                       map="fixture")
            self.rows.append(row)
            self.refs.append(ref)
            self.centers.append(bank.ids.project(i, meta, row, bank.ids._export(row), vocabulary))

    def diagnose(self):
        return bank.diagnose()

    def test_pinned_load_and_parity_with_solution_space(self):
        for i, row in enumerate(self.rows):
            export, scores = bank.s1.inputs(row)
            self.assertEqual(bank.s1.episode(i, row, export, scores)["baseline_id"],
                             self.centers[i].top[0])
        r = self.diagnose()
        self.assertEqual((r["score_files"], r["directed_pairs"]), (5, 10))
        self.assertEqual(r["score_bytes"], sum(len(Path(x["path"]).read_bytes()) for x in self.refs))
        a = r["all_centers"]
        self.assertEqual((a["centers"], a["supported"], a["good_supported"]), (5, 1, 1))
        self.assertEqual((a["current"]["net_pp_all"], a["current"]["net_pp_supported"]), (-5, -25))
        self.assertEqual((a["uniform_matched"]["net_pp_all"], a["excess_pp_all"]), (-2.5, -2.5))
        self.assertEqual(r["rules"]["good_baseline_pdm_gte"], .95)
        self.assertEqual(r["rules"]["safety"], list(SAFETY))
        self.assertEqual(r["cohorts"], dict(good=2, fixed=3, legacy=2))
        self.assertEqual(r["decision"]["signal"], "not_better_than_both")
        self.assertFalse(r["decision"]["zero_budgets_met"])
        self.assertFalse(bank._good(.9499999999999998))
        self.assertTrue(bank._good(.95))
        report = json.dumps(r, allow_nan=False)
        self.assertTrue(all(c.token not in report for c in self.centers))

    def test_marker_index_rank_export_scores_chain(self):
        root = bank.s1.SOURCE
        h = root / "rank"
        # s1.bank verifies 1180 canonical tokens. Only the five synthetic rows with
        # exports are passed on to H1.1 and scored; no production-sized data fixture.
        pad = [dict(token=f"{i:016x}") for i in range(5, 1180)]
        idx = save(root / "index.json", dict(query_authorized=False, rows=self.rows + pad))
        marker = save(root / "verified.json", dict(status="PASS", query_authorized=False,
                                                 artifacts={"index.json": idx["sha256"]}))
        save(h / "execution.json", dict(revision=bank.ids.RANK_REV, dirty=False, exit_status=0, job_id=367493))
        meta = "\n".join(json.dumps(example(i)[0]) for i in range(5))
        (h / "centers.jsonl").write_text(meta, encoding="utf-8")
        for key, array in zip(("offsets", "donors", "scores"), self.arrays):
            np.save(h / f"full-current-{key}.npy", array, allow_pickle=False)
        hm = save(h / "verified.json", dict(status="PASS", query_authorized=False,
                                            schema="h1.1-full-ranking-descriptive-v1",
                                            artifacts={p.name: bank.s1.digest(p.read_bytes()) for p in h.iterdir()}))
        with patch.multiple(bank.s1, MARKER=marker["sha256"], INDEX=idx["sha256"],
                            bank=lambda m, i: self.read_bank(m, i)[:5]), \
                patch.multiple(bank.ids, RANK_DIR=h, RANK_PIN=hm["sha256"], _inputs=self.inputs):
            self.assertEqual(self.diagnose()["all_centers"]["excess_pp_all"], -2.5)
            for path in (root / "verified.json", root / "index.json", h / "verified.json",
                         h / "full-current-donors.npy", Path(self.rows[0]["files"]["export"]["path"]),
                         Path(self.refs[2]["path"])):
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "SHA"):
                    self.diagnose()
                path.write_bytes(raw)

    def test_signal_and_protection_are_independent(self):
        t = dict(current=dict(net_pp_all=1, good_changed=0, any_safety_drop=0),
                 excess_pp_all=.5, donors_disagree_on_warning=1)
        drops = {p: dict(current_pp_all=.2, excess_pp_all=.1) for p in "xyzw"}
        r = dict(all_centers=t, by_prefix=dict.fromkeys(drops), without_target_prefix=drops)
        self.assertEqual(bank._decision(r)["signal"], "stable_positive")
        self.assertTrue(bank._decision(r)["zero_budgets_met"])
        for field in ("good_changed", "any_safety_drop"):
            with patch.dict(t["current"], {field: 1}):
                self.assertEqual(bank._decision(r)["signal"], "stable_positive")
                self.assertFalse(bank._decision(r)["zero_budgets_met"])
        for field in ("current_pp_all", "excess_pp_all"):
            with patch.dict(drops["z"], {field: 0}):
                self.assertEqual(bank._decision(r)["signal"], "fragile")
        for obj, change in ((t, dict(excess_pp_all=0)), (t["current"], dict(net_pp_all=0))):
            with patch.dict(obj, change):
                self.assertEqual(bank._decision(r)["signal"], "not_better_than_both")
        with patch.dict(t, donors_disagree_on_warning=0, excess_pp_all=0):
            self.assertEqual(bank._decision(r)["signal"], "no_donor_contrast")

    def test_reject_wrong_good_or_protocol_counts(self):
        for key in ("good", "legacy", "fixed"):
            with patch.dict(bank.s1.COHORTS, {key: 0}), self.assertRaisesRegex(ValueError, "cohort parity"):
                self.diagnose()

    def test_only_needed_labels_in_each_projection(self):
        plan = bank.pair.prepare(self.centers, *self.arrays)
        donors, targets, _, _ = bank._outcomes(self.centers, plan)
        self.assertEqual([sorted(donors[c.token]) for c in self.centers], [[4, 7], [], [], [4, 7], []])
        self.assertEqual(donors[plan[0].token], {4: .25, 7: .75})
        self.assertEqual(list(targets), [plan[2].token])
        self.assertEqual(set(targets[plan[2].token]), {4, 7})

    def test_risk_reads_only_requested_donor_fields_and_uses_same_pins(self):
        plan = bank.pair.prepare(self.centers, *self.arrays)
        donors, targets, _, _ = bank._outcomes(self.centers, plan, with_risk=True)
        self.assertEqual([sorted(donors[c.token]) for c in self.centers], [[4, 7], [], [], [4, 7], []])
        self.assertEqual(donors[plan[0].token], {4: metrics(.25), 7: {"pdm_score": .75}})
        self.assertEqual(targets[plan[2].token], {4: metrics(.95), 7: metrics(.7)})
        with patch.object(risk, "_audit") as audit, patch.object(bank, "_read_scores",
                                                                 wraps=bank._read_scores) as read:
            t = risk.diagnose()
            audit.assert_called_once()
            self.assertEqual(read.call_count, 5)
        self.assertEqual((t["score_files"], t["supported"], t["risk"]["target_flags"]), (5, 1, 0))
        self.assertEqual(t["classes"]["L"]["current"]["good_harmed"], 1)
        self.assertEqual(t["classes"]["L"]["uniform_matched"]["net_pp_all"], -2.5)
        # A drift in coverage must stop the read, not become a missing label.
        with patch.object(bank, "_read_scores") as read, patch.object(bank, "SUPPORTED", 2):
            with self.assertRaisesRegex(ValueError, "support"):
                risk.diagnose()
            read.assert_not_called()
        self.refs[-1]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "score SHA"):
            risk.diagnose()

    def test_confirmation_with_real_projection_and_no_replay(self):
        # Baselines of 0, 2 and 3 all have ID 4. Change the same safety field
        # in every copy; the existing safe oracle (limited by a different field) stays fixed.
        for i in (0, 2, 3):
            path = Path(self.refs[i]["path"])
            sc = json.loads(path.read_bytes())
            for m in (sc["baseline"], sc["baseline_repeat"], sc["forward"]["4"], sc["reverse"]["4"]):
                m[SAFETY[0]] = .5
            self.refs[i].update(save(path, sc))
        with patch.object(confirmation, "_audit") as audit, patch.object(
                bank, "_read_scores", wraps=bank._read_scores) as read, patch.object(
                risk, "evaluate", side_effect=AssertionError("replay")):
            t = confirmation.diagnose()
            audit.assert_called_once()
            self.assertEqual(read.call_count, 5)
        self.assertEqual((t["score_files"], t["supported"], t["target_flags"]), (5, 1, 1))
        self.assertEqual(t["raw"]["C"]["triple"], 1)
        self.assertEqual(t["raw"]["U_C+"]["triple"], 1)
        self.assertEqual(t["raw"]["B"]["high"], 1)
        self.assertEqual(t["primary"]["status"], "constant_E")
        with patch.object(bank, "_read_scores") as read, patch.object(bank, "SUPPORTED", 2):
            with self.assertRaisesRegex(ValueError, "support"):
                confirmation.diagnose()
            read.assert_not_called()
        self.refs[-1]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "score SHA"):
            confirmation.diagnose()

    def test_fail_before_scores_on_population_support_or_ranking_change(self):
        with patch.object(bank, "_read_scores") as read:
            with patch.object(bank.ids, "SIZE", (5, 4, 11)), self.assertRaisesRegex(ValueError, "population"):
                self.diagnose()
            with patch.object(bank, "SUPPORTED", 2), self.assertRaisesRegex(ValueError, "support"):
                self.diagnose()
            self.arrays[1][-1] = 3  # same prefix
            with self.assertRaisesRegex(ValueError, "compatible pool"):
                self.diagnose()
            read.assert_not_called()

    def test_reject_other_sources_before_first_read(self):
        with patch.object(bank, "_read_scores") as read:
            for i, substitute in ((0, self.refs[3]["path"]), (1, self.refs[2]["path"]),
                                  (4, self.refs[4]["path"].replace("1" * 32, "2" * 32)),
                                  (4, self.refs[4]["path"].replace("scores.json", "episode.json"))):
                with patch.dict(self.refs[i], path=substitute), self.assertRaisesRegex(ValueError, "score path"):
                    self.diagnose()
            with patch.dict(self.rows[-1], token=self.rows[0]["token"]), self.assertRaisesRegex(
                    ValueError, "score identity"):
                self.diagnose()
            read.assert_not_called()

    def test_unmatched_record_still_requires_pin_and_unique_keys(self):
        ref = self.refs[-1]
        path = Path(ref["path"])
        raw = path.read_bytes().replace(b'{"forward":', b'{"forward": {}, "forward":', 1)
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "score SHA"):
            self.diagnose()
        ref["sha256"] = bank.s1.digest(raw)
        with self.assertRaisesRegex(ValueError, "duplicate score key"):
            self.diagnose()

    def test_reject_bad_scores_even_with_matching_sha(self):
        ref = self.refs[2]
        path = Path(ref["path"])
        raw = path.read_bytes()
        for case in ("id", "repeat", "bool", "baseline", "guard"):
            sc = json.loads(raw)
            if case == "id":
                for d in ("forward", "reverse"):
                    sc[d]["8191"] = sc[d].pop("7")
            elif case == "repeat":
                sc["reverse"]["7"]["pdm_score"] = 0
            elif case == "bool":
                sc["reverse"]["7"][SAFETY[0]] = True  # compares equal to 1.0
            elif case == "baseline":
                sc["baseline_repeat"] = sc["reverse"]["7"]
            else:
                for d in ("forward", "reverse"):
                    sc[d]["100"][SAFETY[-1]] = 1
            ref.update(save(path, sc))
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.diagnose()

    def test_reject_index_parity_loss(self):
        for field in ("baseline", "oracle", "R", "safe_oracle", "R_safe"):
            with self.subTest(field=field), patch.dict(self.rows[2], {field: .125}):
                with self.assertRaisesRegex(ValueError, "A9.7 score parity"):
                    self.diagnose()
