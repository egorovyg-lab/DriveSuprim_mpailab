"""Synthetic engineering evidence only; never opens real data or launches Slurm."""
import ast
import copy
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import audit as a


def fixture():
    frames, histories, diagnostics, old = {}, {}, [], {}
    # Two segments in ONE prefix, another prefix of same car, plus Singapore.
    for j, (sid, segment, start, base, regret, map_name) in enumerate((
        ("2021.01.01.00.00.00_veh-1", "00000_00100", 0, 0, 30, "boston"),
        ("2021.01.01.00.00.00_veh-1", "00100_00200", 5000000, 40, 25, "boston"),
        ("2021.01.01.00.01.00_veh-1", "00000_00100", 10000000, 0, 30, "boston"),
        ("2021.01.02.00.00.00_veh-2", "00000_00100", 0, 100, 0, "sg-one-north"))):
        log = sid + "_" + segment
        ids = ["%016x" % (j*100+i+1) for i in range(11)]
        for i, token in enumerate(ids):
            frames[token] = dict(token=token, log_name=log, session_id=sid, index=i,
                                 timestamp_us=start+i*500000, map_name=map_name,
                                 driving_command=[0, 1, 0, 0],
                                 ego_dynamic_state=[0, 0, 0, 0], camera_paths=[])
        t = ids[-1]
        histories[t] = dict(token=t, log_name=log, session_id=sid,
                            timestamp_us=start+5000000, frame_ids=ids)
        ranks = {k: dict(available_gain_pp=dict(guaranteed=regret, possible=regret))
                 for k in ("64", "256")}
        diagnostics.append(dict(token=t, log_name=log, session_id=sid, map=map_name,
                                command="forward", baseline_pp=base, R_pp=regret,
                                origin="remaining", protocol="fixed",
                                ordinary_rank=dict(topk=copy.deepcopy(ranks)),
                                safe_rank=dict(topk=copy.deepcopy(ranks))))
        old[t] = dict(token=t, map=map_name, command="forward", baseline=base/100,
                      R=regret/100, origin="remaining", protocol="fixed")
    return diagnostics, old, histories, frames


class AuditTests(unittest.TestCase):
    def rows(self):
        return a.join(*fixture(), expected=None)

    def test_prefix_and_closed_boundaries(self):
        rows = self.rows()
        self.assertEqual(rows[0]["session_id"], rows[1]["session_id"])
        self.assertEqual(a.gap(rows[0], rows[1]), 0)
        links = a.segment_links(rows, "log_name")
        pair = next(p for p in links["same_vehicle_or_shared_frame_pairs"] if p["same_prefix"])
        self.assertEqual(pair["actual_history_overlap_pairs"], 1)
        self.assertTrue(pair["suspicious"])
        self.assertEqual(a.temporal(rows)["overlapping_pairs"], 1)
        self.assertEqual(a.prefix(rows[0]["log_name"]), rows[0]["session_id"])
        with self.assertRaises(ValueError):
            a.prefix("not_a_segment")

    def test_leave_whole_prefix_out_and_singapore(self):
        rows = self.rows()
        support = a.support(rows, "R256_gt20")["map_command"]["per_case"]
        self.assertEqual([x["other_cases"] for x in support], [1, 1, 2])
        self.assertEqual([x["other_prefixes"] for x in support], [1, 1, 1])
        report = a.summarize(rows)
        self.assertEqual(report["slices"]["without_singapore"]["all"]["n"], 3)
        self.assertEqual(report["slices"]["all_maps"]["baseline_ge95"]
                         ["leave_prefix_out_support"]["map_command"]["no_support"], 1)
        empty = a.support([], "baseline_eq0")["command"]
        self.assertEqual(empty["denominator"], 0)
        self.assertIsNone(empty["other_cases"]["median"])

    def test_concentration_and_r256_classification(self):
        rows = self.rows()
        rows[0]["topk"]["ordinary"]["64"]["available_gain_pp"]["guaranteed"] = 0
        self.assertTrue(a.member(rows[0], "R256_gt20"))
        item = a.distribution(rows[:3], "session_id")
        self.assertEqual(item["containing_groups"], 2)
        self.assertAlmostEqual(item["hhi"], 5/9)
        self.assertAlmostEqual(item["top1_fraction"], 2/3)
        self.assertIsNone(a.distribution([], "session_id")["hhi"])
        self.assertFalse(a.member(dict(R256_pp=20, baseline_pp=50), "R256_gt20"))
        self.assertFalse(a.member(dict(R256_pp=20, baseline_pp=50), "baseline_lt50"))
        self.assertTrue(a.member(dict(R256_pp=20, baseline_pp=95), "baseline_ge95"))

    def test_schema_causality_and_counts_fail_closed(self):
        for mutate in (
            lambda x: x[0].append(copy.deepcopy(x[0][0])),
            lambda x: x[2][next(iter(x[2]))].update(session_id="wrong"),
            lambda x: x[2][next(iter(x[2]))]["frame_ids"].reverse(),
            lambda x: x[3][next(iter(x[3]))].update(timestamp_us=500001),
            lambda x: x[3][next(iter(x[3]))].update(index=True),
            lambda x: x[0][0].update(map="wrong"),
            lambda x: x[0][0].update(R_pp=float("nan")),
        ):
            f = fixture()
            mutate(f)
            with self.assertRaises((ValueError, KeyError)):
                a.join(*f, expected=None)
        with self.assertRaises(ValueError):
            a.join(*fixture())

    def test_shared_history_frames(self):
        rows = self.rows()
        second = copy.deepcopy(rows[0])
        second["token"] = "ffffffffffffffff"
        second["start_us"] += 2500000
        second["end_us"] += 2500000
        second["timestamp_us"] += 2500000
        second["frame_ids"] = rows[0]["frame_ids"][5:] + ["extra"+str(i) for i in range(5)]
        t = a.temporal([rows[0], second])
        self.assertEqual(t["frame_sharing_pairs"], 1)
        self.assertEqual(len(t["overlapping_or_frame_sharing_pairs"][0]["shared_frame_ids"]), 6)
        self.assertEqual(t["nearest"][0]["signed_history_gap_us"], -2500000)

    def test_timestamp_tolerance_boundaries(self):
        for delta in (-50000, 50000):
            f = fixture()
            ids = f[2][f[0][0]["token"]]["frame_ids"]
            f[3][ids[1]]["timestamp_us"] += delta
            self.assertEqual(len(a.join(*f, expected=None)), 4)
        f = fixture()
        ids = f[2][f[0][0]["token"]]["frame_ids"]
        f[3][ids[1]]["timestamp_us"] += 50001
        with self.assertRaises(ValueError):
            a.join(*f, expected=None)

    def make_chain(self, root):
        src, a97 = root / "a98", root / "a97"
        src.mkdir()
        a97.mkdir()
        tables = root / "inputs" / "a7"
        tables.mkdir(parents=True)
        diagnostics, old, histories, frames = fixture()
        def write(path, value):
            path.write_bytes(a.d.canonical(value))
            return a.d.digest(path)
        sources = {}
        for name, data in (("bank_history", histories), ("bank_frames", frames)):
            path = tables / (name+".jsonl")
            path.write_bytes(b"".join(a.d.canonical(r) for r in data.values()))
            sources[str(path)] = a.d.digest(path)
        counts = dict(episodes=4)
        index = dict(schema="a9.7-offline-bank-v1", scope=a.d.SCOPE,
                     query_authorized=False, counts=counts, sources=sources, rows=list(old.values()))
        ip = write(a97 / "index.json", index)
        mp = write(a97 / "verified.json", dict(status="PASS", schema=index["schema"],
                   scope=a.d.SCOPE, query_authorized=False, counts=counts,
                   artifacts={"index.json": ip}))
        identity = dict(root=str(a97), verified_sha256=mp)
        used = dict(sources)
        used.update({str(a97 / "index.json"): ip, str(a97 / "verified.json"): mp})
        ledger = dict(used=used, source=identity)
        lp = write(src / "inputs.json", ledger)
        (src / "per_episode.jsonl").write_bytes(b"".join(a.d.canonical(r) for r in diagnostics))
        artifacts = {"inputs.json": lp, "per_episode.jsonl": a.d.digest(src / "per_episode.jsonl"),
                     "report.json": "0"*64, "execution.json": "0"*64, "summary.txt": "0"*64}
        pin = write(src / "verified.json", dict(status="PASS", schema=a.d.SCHEMA, scope=a.d.SCOPE,
                    query_authorized=False, counts=counts, source=identity, artifacts=artifacts))
        return src, pin, a97, mp, ledger

    def test_authentication_exact_read_allowlist_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, pin, old, op, ledger = self.make_chain(Path(tmp).resolve())
            diagnostics, index, histories, frames, reader = a.authenticate(src, pin, old, op)
            rows = a.join(diagnostics, index, histories, frames, expected=None)
            self.assertEqual(len(reader.used), 7)
            self.assertFalse(any("offline" in k or "scores" in k or "query" in k
                                 for k in reader.used))
            out = Path(tmp).resolve() / "out"
            out.mkdir()
            a.publish(out, rows, reader, dict(exit_status=0))
            marker = a.d.decode((out / "verified.json").read_bytes())
            self.assertEqual(marker["status"], "PASS")
            self.assertTrue(all(a.d.digest(out / n) == h for n, h in marker["artifacts"].items()))
            with self.assertRaises(FileExistsError):
                a.d.save_marker(out / "verified.json", marker)
            path = Path(next(k for k in ledger["used"] if k.endswith("bank_history.jsonl")))
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                a.authenticate(src, pin, old, op)
            with self.assertRaises(ValueError):
                a.authenticate(src, "0"*64, old, op)
            with self.assertRaises(ValueError):
                reader.recheck()

    def test_table_schema_and_duplicate_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp).resolve() / "table.jsonl"
            p.write_bytes(b'{"token":"x","extra":0}\n')
            r = a.d.Reader({str(p): a.d.digest(p)})
            with self.assertRaises(ValueError):
                a.table(r, p, a.HISTORY_FIELDS)
            row = next(iter(fixture()[2].values()))
            p.write_bytes(a.d.canonical(row) * 2)
            r.sources[str(p)] = a.d.digest(p)
            with self.assertRaises(ValueError):
                a.table(r, p, a.HISTORY_FIELDS)
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                a.d.decode(raw)

    def test_marker_schema_and_ledger_sha_binding(self):
        for error in ("schema", "authorization", "ledger"):
            with tempfile.TemporaryDirectory() as tmp:
                src, pin, old, op, ledger = self.make_chain(Path(tmp).resolve())
                marker = a.d.decode((src / "verified.json").read_bytes())
                if error == "schema":
                    marker["schema"] = "other"
                elif error == "authorization":
                    marker["query_authorized"] = True
                else:
                    ledger["used"][str(old / "index.json")] = "0"*64
                    (src / "inputs.json").write_bytes(a.d.canonical(ledger))
                    marker["artifacts"]["inputs.json"] = a.d.digest(src / "inputs.json")
                (src / "verified.json").write_bytes(a.d.canonical(marker))
                pin = a.d.digest(src / "verified.json")
                with self.assertRaises(ValueError):
                    a.authenticate(src, pin, old, op)

    def test_allocation_guards(self):
        env = dict(SLURM_JOB_ID="1", SLURM_NNODES="1", SLURM_NTASKS="1",
                   SLURM_CPUS_PER_TASK="1", CUDA_VISIBLE_DEVICES="")
        env.update({k: "1" for k in a.d.THREADS})
        a.d.allocation(env, "compute01", (3, 9))
        for key, value in (("SLURM_CPUS_PER_TASK", "2"), ("SLURM_GPUS", "1"),
                           ("CUDA_VISIBLE_DEVICES", "0")):
            with self.assertRaises(ValueError):
                a.d.allocation(dict(env, **{key: value}), "compute01", (3, 9))
        with self.assertRaises(ValueError):
            a.d.allocation(env, "slurm-master01", (3, 9))

    def test_python39_ast(self):
        for path in a.HERE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))


if __name__ == "__main__":
    unittest.main()
