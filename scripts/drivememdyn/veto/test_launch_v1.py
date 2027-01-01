"""Synthetic Veto login and allocated-node checks. Never contact Slurm."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.drivememdyn import veto
from scripts.drivememdyn.veto import confirmation, cpu_v1, launch_v1 as launch
from scripts.drivememdyn.veto.test_confirmation import synthetic_bank


class UserChecks(unittest.TestCase):
    def setUp(self):
        os_mock = patch.object(launch, "os")
        self.os = os_mock.start()
        self.addCleanup(os_mock.stop)
        self.os.geteuid.return_value = self.os.getuid.return_value = 87654
        self.os.getpid.return_value = 412
        self.outputs = {
            "lfs": (0, "/scratch 1024 66560 68000 - 100 0 0 -\n", ""),
            "ps": (0, " 412 python3\n 413 ps\n", ""),
            "squeue": (0, "", ""),
        }

        def fake(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, *self.outputs[cmd[0]])

        run = patch.object(launch.subprocess, "run", side_effect=fake)
        self.run = run.start()
        self.addCleanup(run.stop)

    def test_numeric_uid_for_all_probes(self):
        self.assertEqual(launch.user_checks(), (65536, self.outputs["ps"][1]))
        self.assertEqual([c.args[0] for c in self.run.call_args_list], [
            ("lfs", "quota", "-u", "87654", "/scratch"),
            ("ps", "-u", "87654", "-o", "pid=,comm="),
            ("squeue", "-h", "-u", "87654", "-o", "%i %T %j"),
        ])

    def test_other_jobs_do_not_block(self):
        self.outputs["squeue"] = (0, "356056 PENDING other\n456 RUNNING other job\n", "")
        self.assertEqual(launch.user_checks(), (65536, self.outputs["ps"][1]))

    def test_ambiguous_identity(self):
        for real, effective in ((87654, 76543), (0, 0)):
            self.os.getuid.return_value, self.os.geteuid.return_value = real, effective
            with self.assertRaisesRegex(SystemExit, "real and effective UID"):
                launch.user_checks()
        self.run.assert_not_called()

    def test_fail_closed(self):
        for tool, reply, reason in (
            ("ps", (1, "", "error: user name does not exist"), "ps UID probe"),
            ("ps", (0, " 4120 python3\n 413 ps\n", ""), "launcher PID"),
            ("ps", (0, " 412 python3\n 414 rsync\n", ""), "transfer"),
            ("squeue", (0, "", "invalid user"), "squeue UID probe"),
            ("squeue", (0, "123 RUNNING\n", ""), "unknown squeue"),
            ("squeue", (0, "123 RUNNING veto-conf\n", ""), "duplicate Veto"),
            ("squeue", (0, "123 PENDING other\n124 PENDING veto-conf\n", ""), "duplicate Veto"),
            ("lfs", (1, "", ""), "lfs UID probe"),
        ):
            with self.subTest(reason=reason), patch.dict(self.outputs, {tool: reply}):
                with self.assertRaisesRegex(SystemExit, reason):
                    launch.user_checks()


class MetadataTests(unittest.TestCase):
    def test_reference_checks_risk_and_known_good_lower_bound_before_claim(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        path = root / "veto-v1-risk-once01" / "result.json"
        path.parent.mkdir()
        sizes = dict(export_bytes=789, score_bytes=123)
        risk = dict(target_flags=25, target_high_overlap=0, precision=dict(current_count=30),
                    current=dict(tp=5., same_component_hits=3.))
        swaps = dict(good_changed=3.)
        t = dict(schema="veto-risk-transfer-v1", centers=1180, good_supported=378, supported=551,
                 by_prefix={f"private-{i}": {} for i in range(29)}, risk=risk, classes=dict(D=dict(current=swaps)))
        info = dict(job="382957", launch_sha256=launch.RISK_LAUNCH, launch=dict(inputs=sizes))
        result = dict(execution=info, transfer=t)
        raw = json.dumps(result).encode()
        with patch.multiple(launch, RT=root, RISK_RESULT=launch.sha(raw)):
            with self.assertRaisesRegex(SystemExit, "unavailable"):
                launch.check_risk_receipt()
            path.write_bytes(raw)
            with patch("sys.stdout", new_callable=io.StringIO) as log:
                self.assertEqual(launch.check_risk_receipt(), sizes)
                self.assertNotIn("private", log.getvalue())
                self.assertIn("VETO REFERENCE OK job=382957", log.getvalue())
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(SystemExit, "result SHA"):
                launch.check_risk_receipt()
            for entry, change in ((info, dict(job="382944")), (info, dict(launch_sha256="wrong")),
                                  (t, dict(schema="veto-pair-transfer-v1")), (t, dict(good_supported=379)),
                                  (risk, dict(target_high_overlap=1)), (risk["precision"], dict(current_count=29)),
                                  (risk["current"], dict(tp=6)), (risk["current"], dict(same_component_hits=4)),
                                  (swaps, dict(good_changed=2))):
                with patch.dict(entry, change):
                    changed = json.dumps(result).encode()
                    path.write_bytes(changed)
                    with patch.object(launch, "RISK_RESULT", launch.sha(changed)):
                        with self.assertRaisesRegex(SystemExit, "382957 (identity|audit constants)"):
                            launch.check_risk_receipt()

    def test_pins_and_metadata_only(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        a, h = root / launch.A97, root / launch.H11
        a.mkdir()
        h.mkdir()

        def write(path, obj):
            data = json.dumps(obj).encode()
            path.write_bytes(data)
            return launch.sha(data)

        # Deliberately not JSON. Login must only stat the individual files.
        export, scores = root / "export", root / "scores"
        export.write_bytes(b"x")
        scores.write_bytes(b"xyz")
        a8 = dict(origin="a8", files=dict(export=dict(path=str(export)), scores=dict(path=str(scores))))
        bulk = dict(origin="remaining", files={"score/export.json": dict(path=str(export)),
                                               "score/scores.json": dict(path=str(scores))})
        pin = write(a / "index.json", dict(query_authorized=False, rows=[a8, bulk]*590))
        hm = {k: write(h / k, [0]) for k in ("execution.json", "centers.jsonl", "full-current-offsets.npy",
                                              "full-current-donors.npy", "full-current-scores.npy")}
        markers = {folder.name: write(folder / "verified.json",
                                      dict(query_authorized=False, status="PASS", artifacts=artifacts))
                   for folder, artifacts in ((a, {"index.json": pin}), (h, hm))}
        with patch.multiple(launch, BASE=root, RT=root, MARKERS=markers, INDEX=pin):
            self.assertEqual(launch.input_metadata(), dict(export_bytes=1180, score_bytes=3540))
            for path in (a / "verified.json", a / "index.json", h / "verified.json", *(h / k for k in hm)):
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.assertRaisesRegex(SystemExit, "metadata SHA"):
                    launch.input_metadata()
                path.write_bytes(raw)
            scores.write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "scores metadata row"):
                launch.input_metadata()


class BatchTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(root.cleanup)
        self.out = Path(root.name).resolve() / launch.OUT.name
        self.env = {"SBATCH_WAIT": "1", "SRUN_IMMEDIATE": "1"}
        self.host = "slurm-master01"
        self.source = Path(launch.__file__).read_bytes().replace(b"\r\n", b"\n")
        self.payload = {}
        for name in launch.FILES:
            p = Path(launch.__file__).parent / name if name == "cpu_v1.py" else Path(name)
            self.payload[name] = base64.b64encode(p.read_bytes().replace(b"\r\n", b"\n")).decode()
        self.submit_result = subprocess.CompletedProcess([], 0, "54321;cluster\n")
        self.accounting = "54321|veto-conf|COMPLETED|0:0|00:00:07\n"
        self.submissions = []
        self.cpu = []
        self.cpu_exit = 0
        self.storage = Mock()
        self.reference = Mock(return_value=dict(score_bytes=12345, export_bytes=67890))
        self.metadata = Mock(return_value=dict(score_bytes=12345, export_bytes=67890))
        self.probes = Mock(return_value=(70000, "123 python3\n124 ps\n"))
        fake_os = SimpleNamespace(umask=lambda _: None, fsync=os.fsync, path=os.path, environ=self.env,
                                  uname=lambda: SimpleNamespace(nodename=self.host),
                                  getenv=self.env.get, geteuid=lambda: self.out.stat().st_uid)
        fake_cli = SimpleNamespace(check_output=lambda *a, **k: "pr0201\n", run=self.run_cli,
                                   PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
        mocks = patch.multiple(launch, OUT=self.out, os=fake_os, subprocess=fake_cli,
                               storage_checks=self.storage, user_checks=self.probes, input_metadata=self.metadata,
                               check_risk_receipt=self.reference,
                               user_id=lambda: "87654", __file__=str(self.out / "launch_v1.py"))
        mocks.start()
        self.addCleanup(mocks.stop)

    def run_cli(self, cmd, **kwargs):
        if cmd[0] == "sbatch":
            self.submissions.append((cmd, kwargs["input"]))
            self.assertEqual(kwargs["cwd"], self.out)
            return self.submit_result
        if cmd[0] == "lfs":
            self.assertEqual(cmd, ("lfs", "quota", "-u", "87654", "/scratch"))
            return subprocess.CompletedProcess(cmd, 0, "/scratch 100 70000 71000 - 1 0 0 -\n", "")
        if cmd[0] == "sacct":
            self.assertEqual(cmd, ("sacct", "-X", "-n", "-P", "-j", "54321",
                                   "--format=JobID,JobName,State,ExitCode,Elapsed"))
            return subprocess.CompletedProcess(cmd, 0, self.accounting, "")
        self.assertEqual(cmd[:-1], launch.cpu_command())
        self.cpu.append(cmd)
        if not self.cpu_exit:
            self.run_wrapper(cmd)
        return subprocess.CompletedProcess(cmd, self.cpu_exit)

    def run_wrapper(self, cmd):
        # Exercise the actual CPU serialization and log format without accessing the bank.
        def module(name):
            return SimpleNamespace(__name__=name, __file__=str(self.out / (name.replace(".", "/") + ".py")))

        fake = module("scripts.drivememdyn.veto.confirmation")
        fake.risk = module("scripts.drivememdyn.veto.risk_transfer")
        fake.bank = module("scripts.drivememdyn.veto.pair_bank")
        fake.ids = module("scripts.drivememdyn.veto.id_coverage")
        fake.pair = module("scripts.drivememdyn.veto.pair_transfer")
        fake.s1 = module("scripts.drivememdyn.solution_space")
        fake.ids.np = SimpleNamespace(__version__="stub")
        fake.diagnose = lambda: dict(
            schema="veto-confirmation-v1", score_bytes=12345, score_files=1180, directed_pairs=638204,
            a97_marker=launch.MARKERS[launch.A97], a97_index=launch.INDEX, h11_marker=launch.MARKERS[launch.H11],
            rules=dict(good_baseline_pdm_gte=.95, flag_any_lt=1),
            cohorts=dict(legacy=14, fixed=1166, good=716), parity_job=382957, **synthetic_bank())
        system = SimpleNamespace(argv=cmd[2:], executable=cmd[0], version="stub", path=[])
        with patch.object(veto, "confirmation", fake, create=True), patch.multiple(
                cpu_v1, __file__=cmd[2], os=launch.os, sys=system, platform=SimpleNamespace(node=lambda: self.host)):
            cpu_v1.main()

    def submit(self, answer="VETO-CONFIRM-ONCE"):
        with patch("builtins.open", return_value=io.StringIO(answer + "\n")):
            launch.launch("a" * 40, self.payload, self.source)

    def allocate(self):
        with patch.object(self, "host", "compute"), patch.object(Path, "cwd", return_value=self.out), patch.dict(
                self.env, SLURM_JOB_NAME="veto-conf", SLURM_JOB_ID="54321", SLURM_NNODES="1", SLURM_NTASKS="1",
                SLURM_CPUS_PER_TASK="1", SLURM_MEM_PER_NODE="2048"):
            with (self.out / "veto-54321.log").open("a") as log, patch("sys.stdout", log):
                launch.run_batch(self.submissions[0][1].split("--batch ")[1].strip())

    def report(self):
        with patch.object(Path, "cwd", return_value=self.out), patch("sys.stdout", new_callable=io.StringIO) as log:
            launch.report()
            return log.getvalue()

    def test_queue_then_allocate_once(self):
        self.submit()
        self.assertEqual(self.probes.call_count, 2)
        self.reference.assert_called_once_with()
        self.metadata.assert_called_once_with()
        self.assertEqual(self.out.name, "veto-v1-confirm-once01")
        self.assertFalse(self.cpu or (self.out / "completed.json").exists())
        self.assertEqual(len(self.submissions), 1)
        cmd, script = self.submissions[0]
        self.assertTrue({"--parsable", "--no-requeue", "--cpus-per-task=1", "--mem=2048",
                         "--ntasks=1", "--nodes=1", "--time=00:10:00", "--job-name=veto-conf"} <= set(cmd))
        self.assertFalse(any(x.startswith(("--immediate", "--wait", "--gres", "--gpus")) for x in cmd))
        self.assertFalse({"SBATCH_WAIT", "SRUN_IMMEDIATE"} & self.env.keys())
        self.assertIn(launch.sha(self.source), script)
        receipt = json.loads((self.out / "submitted.json").read_bytes())
        self.assertEqual(receipt["job"], "54321")
        self.assertIn(receipt["launch_sha256"], script)
        with self.assertRaisesRegex(SystemExit, "one-shot"):
            self.submit()
        self.allocate()
        self.assertEqual(self.storage.call_count, 3)
        done = json.loads((self.out / "completed.json").read_bytes())
        self.assertEqual(done, dict(job="54321", cpu_exit=0,
                                    sha256=launch.sha((self.out / "result.json").read_bytes())))
        report = self.report()
        self.assertIn("VETO COMPLETE job=54321 sha256=" + done["sha256"], report)
        self.assertIn("VETO_LAUNCH_SHA256=" + receipt["launch_sha256"], report)
        t = json.loads((self.out / "result.json").read_bytes())["transfer"]
        for key in ("raw", "losses", "primary", "descriptive", "concentration"):
            self.assertEqual(json.loads(report.split("VETO_" + key.upper() + " ")[1].splitlines()[0]), t[key])
        self.assertNotIn("VETO_RAW", (self.out / "veto-54321.log").read_text())
        self.assertNotRegex(report, r"private-|hidden-|by_prefix|launch\.json|\b87654\b|veto-v1-confirm-once01")
        self.check_rows(report)
        with self.assertRaisesRegex(SystemExit, "existing CPU attempt"):
            self.allocate()
        self.assertEqual((len(self.cpu), len(self.submissions)), (1, 1))

    def check_rows(self, report):
        # Reconstruct only from anonymous sufficient statistics, not the result file.
        rows = [s.split()[1:] for s in report.splitlines() if s.startswith("P ")]
        self.assertEqual(len(rows), 29)
        self.assertEqual([len(s) for s in rows], [26]*29)
        self.assertEqual([sum(float(s[j]) for s in rows) for j in range(4)], [1180, 551, 25, 30])
        for i, row in enumerate(rows):
            sums = [sum(float(other[j]) for l, other in enumerate(rows) if l != i) for j in range(16)]
            self.assertEqual(float(row[16]), sums[3])
            m = min(sums[4::3])
            self.assertEqual(float(row[17]), m)
            for j, field in enumerate((1, 2)):
                rates = [sums[k+field]/sums[k] for k in (4, 7, 10, 13)]
                for l, control in enumerate(rates[1:]):
                    self.assertAlmostEqual(float(row[18 + 3*j + l]), m * (rates[0]-control))
            self.assertEqual(row[24:], ["A=E,A=U_B,E=U_B", "positive"])

    def test_report_empty_primary_is_a_result_too(self):
        self.submit()
        # A first donor exists, but no eligible second on any alert.
        with patch.object(confirmation, "_pools", side_effect=lambda plan: ((),)*len(plan)):
            self.allocate()
        report = self.report()
        rows = [s.split() for s in report.splitlines() if s.startswith("P ")]
        self.assertEqual(len(rows), 29)
        for s in rows:
            self.assertEqual(s[-9:], ["0"] + ["NA"]*6 + ["-", "empty"])
        self.assertIn('"precision":null', report)
        self.assertIn('"discuss_next_check":false', report)
        self.assertIn('"stop_no_tp":true', report)
        self.assertIn("VETO COMPLETE job=54321", report)

    def test_no_claim_on_cancel_or_second_probe_failure(self):
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("")
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("VETO-ONCE")  # old confirmation is never valid
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("VETO-PAIR-ONCE")
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("VETO-RISK-ONCE")
        self.probes.side_effect = [(70000, "123 python3\n"), SystemExit("duplicate Veto job")]
        with self.assertRaisesRegex(SystemExit, "duplicate Veto"):
            self.submit()
        self.assertFalse(self.out.exists() or self.submissions)

    def test_gate_metadata_and_new_sources(self):
        for name in launch.FILES:
            with patch.dict(self.payload, {name: ""}):
                with self.assertRaisesRegex(SystemExit, "damaged source payload"):
                    self.submit()
        self.reference.side_effect = SystemExit("382957 audit constants")
        with self.assertRaisesRegex(SystemExit, "382957 audit constants"):
            self.submit()
        self.metadata.assert_not_called()
        self.reference.side_effect = None
        self.metadata.side_effect = SystemExit("score unavailable")
        with self.assertRaisesRegex(SystemExit, "score unavailable"):
            self.submit()
        self.assertFalse(self.out.exists() or self.submissions)

    def test_reject_score_size_drift(self):
        self.metadata.return_value["score_bytes"] += 1
        with self.assertRaisesRegex(SystemExit, "sizes differ"):
            self.submit()
        self.assertFalse(self.out.exists() or self.submissions)
        self.reference.return_value["score_bytes"] += 1  # now simulate a change after the queue wait
        self.submit()
        with self.assertRaisesRegex(RuntimeError, "score size changed"):
            self.allocate()
        self.assertFalse((self.out / "completed.json").exists())

    def test_reject_incomplete_aggregate_display(self):
        self.submit()
        self.allocate()
        r = json.loads((self.out / "result.json").read_bytes())
        t = r["transfer"]
        g = t["by_prefix"]["hidden-0"]
        for obj, change in ((t, dict(score_files=1179)), (t, dict(supported=550)), (t, dict(raw={})),
                            (t, dict(by_prefix={})), (t["rules"], dict(good_baseline_pdm_gte=.9)),
                            (t, dict(parity_job=382944)), (t["rules"], dict(flag_any_lt=.5)),
                            (g, dict(target_flags=0)), (g["raw"]["A"], dict(high=0)),
                            (g["omit_B"]["mass"], dict(B=0)), (g["omit_B"], dict(m=0)),
                            (t, dict(first_component_hits=4)), (g["omit_B"], dict(gaps={}))):
            with patch.dict(obj, change), self.assertRaisesRegex(SystemExit, "scope"):
                launch.aggregate_lines(r)
        with patch.dict(g["omit_B"], same=["private-prefix"]), self.assertRaisesRegex(SystemExit, "fields"):
            launch.aggregate_lines(r)

    def test_ambiguous_submission_is_not_retried(self):
        self.submit_result.stdout = "54321\n54322\n"
        with self.assertRaisesRegex(SystemExit, "unclear submission ID"):
            self.submit()
        with self.assertRaisesRegex(SystemExit, "one-shot"):
            self.submit()
        self.assertEqual(len(self.submissions), 1)
        self.assertFalse((self.out / "submitted.json").exists() or self.cpu)

    def test_submit_error_keeps_claim(self):
        self.submit_result.returncode = 1
        with self.assertRaisesRegex(SystemExit, "sbatch failed"):
            self.submit()
        self.assertTrue((self.out / "launch.json").is_file())
        with self.assertRaisesRegex(SystemExit, "one-shot"):
            self.submit()
        self.assertEqual(len(self.submissions), 1)
        self.assertFalse((self.out / "submitted.json").exists() or self.cpu)

    def test_no_completion_on_cpu_error(self):
        self.submit()
        self.cpu_exit = 7
        with self.assertRaisesRegex(SystemExit, "CPU task failed"):
            self.allocate()
        self.assertIn("VETO_CPU_EXIT=7", (self.out / "veto-54321.log").read_text())
        self.assertFalse((self.out / "completed.json").exists())

    def test_manifest_and_restart_rejected_before_cpu(self):
        self.submit()
        with patch.dict(self.env, SLURM_RESTART_COUNT="1"), self.assertRaisesRegex(SystemExit, "batch job"):
            self.allocate()
        (self.out / "launch.json").write_bytes(b"{}")
        with self.assertRaisesRegex(SystemExit, "manifest pin"):
            self.allocate()
        self.assertFalse(self.cpu)

    def test_accounting_before_reading_result(self):
        self.submit_result.stdout = "54321\n"
        self.submit()
        self.accounting = "54321|veto-conf|PENDING|0:0|00:00:00\n"
        self.assertIn("NOT FINISHED", self.report())
        for row in ("", "123|veto-conf|COMPLETED|0:0|00:00:07", "54321|veto-risk|COMPLETED|0:0|00:00:07",
                    self.accounting * 2, "54321|veto-conf|FAILED|0:0|00:00:07",
                    "54321|veto-conf|COMPLETED|1:0|00:00:07"):
            self.accounting = row
            with self.subTest(row=row), self.assertRaisesRegex(SystemExit, "do not resubmit"):
                self.report()
        self.assertEqual((len(self.cpu), len(self.submissions)), (0, 1))

    def test_reject_inconsistent_log_result_and_receipt(self):
        self.submit()
        self.allocate()
        log = self.out / "veto-54321.log"
        log.write_text(log.read_text().replace("VETO_RESULT_SHA256=", "VETO_RESULT_SHA256=wrong", 1))
        with self.assertRaisesRegex(SystemExit, "inconsistent log"):
            self.report()
        data = self.out / "result.json"
        data.write_bytes(data.read_bytes() + b"\n")
        with self.assertRaisesRegex(SystemExit, "result binding"):
            self.report()
        (self.out / "submitted.json").write_text(json.dumps(dict(job="54321", launch_sha256="wrong")))
        with self.assertRaisesRegex(SystemExit, "receipt binding"):
            self.report()
        self.assertEqual((len(self.cpu), len(self.submissions)), (1, 1))

    def test_recheck_after_wait(self):
        self.submit()
        self.storage.side_effect = SystemExit("busy lock")
        with self.assertRaisesRegex(SystemExit, "busy lock"):
            self.allocate()
        (self.out / "cpu_v1.py").write_bytes(b"changed while queued")
        with self.assertRaisesRegex(SystemExit, "staged cpu_v1.py"):
            self.allocate()
        self.assertFalse(self.cpu or (self.out / "completed.json").exists())
