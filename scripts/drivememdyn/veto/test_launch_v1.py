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
from scripts.drivememdyn.veto import cpu_v1, launch_v1 as launch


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
            ("squeue", (0, "123 RUNNING veto-pair\n", ""), "duplicate Veto"),
            ("squeue", (0, "123 PENDING other\n124 PENDING veto-pair\n", ""), "duplicate Veto"),
            ("lfs", (1, "", ""), "lfs UID probe"),
        ):
            with self.subTest(reason=reason), patch.dict(self.outputs, {tool: reply}):
                with self.assertRaisesRegex(SystemExit, reason):
                    launch.user_checks()


class MetadataTests(unittest.TestCase):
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
        self.accounting = "54321|veto-pair|COMPLETED|0:0|00:00:07\n"
        self.submissions = []
        self.cpu = []
        self.cpu_exit = 0
        self.storage = Mock()
        self.metadata = Mock(return_value=dict(score_bytes=12345, export_bytes=67890))
        self.probes = Mock(return_value=(70000, "123 python3\n124 ps\n"))
        fake_os = SimpleNamespace(umask=lambda _: None, fsync=os.fsync, path=os.path, environ=self.env,
                                  uname=lambda: SimpleNamespace(nodename=self.host),
                                  getenv=self.env.get, geteuid=lambda: self.out.stat().st_uid)
        fake_cli = SimpleNamespace(check_output=lambda *a, **k: "pr0201\n", run=self.run_cli,
                                   PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
        mocks = patch.multiple(launch, OUT=self.out, os=fake_os, subprocess=fake_cli,
                               storage_checks=self.storage, user_checks=self.probes, input_metadata=self.metadata,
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

        fake = module("scripts.drivememdyn.veto.pair_bank")
        fake.ids = module("scripts.drivememdyn.veto.id_coverage")
        fake.pair = module("scripts.drivememdyn.veto.pair_transfer")
        fake.s1 = module("scripts.drivememdyn.solution_space")
        fake.ids.np = SimpleNamespace(__version__="stub")
        group = dict(supported=19, current=dict(warnings=0, helped=0, harmed=0, good_changed=0,
                                               any_safety_drop=0, net_pp_all=0),
                     uniform_matched=dict(net_pp_all=0), excess_pp_all=0)
        groups = {f"private-{i}": dict(group, centers=40 if i else 60) for i in range(29)}
        omit = {k: dict(centers=1180-g["centers"], supported=532, current_pp_all=0, excess_pp_all=0)
                for k, g in groups.items()}
        fake.diagnose = lambda: dict(
            schema="veto-pair-transfer-v1", score_bytes=12345, score_files=1180, directed_pairs=638204,
            a97_marker=launch.MARKERS[launch.A97], a97_index=launch.INDEX, h11_marker=launch.MARKERS[launch.H11],
            rules=dict(good_baseline_pdm_gte=.95), cohorts=dict(legacy=14, fixed=1166, good=716),
            decision=dict(signal="no_donor_contrast"), all_centers=dict(centers=1180, supported=551),
            by_prefix=groups, without_target_prefix=omit)
        system = SimpleNamespace(argv=cmd[2:], executable=cmd[0], version="stub", path=[])
        with patch.object(veto, "pair_bank", fake, create=True), patch.multiple(
                cpu_v1, __file__=cmd[2], os=launch.os, sys=system, platform=SimpleNamespace(node=lambda: self.host)):
            cpu_v1.main()

    def submit(self, answer="VETO-PAIR-ONCE"):
        with patch("builtins.open", return_value=io.StringIO(answer + "\n")):
            launch.launch("a" * 40, self.payload, self.source)

    def allocate(self):
        with patch.object(self, "host", "compute"), patch.object(Path, "cwd", return_value=self.out), patch.dict(
                self.env, SLURM_JOB_NAME="veto-pair", SLURM_JOB_ID="54321", SLURM_NNODES="1", SLURM_NTASKS="1",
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
        self.metadata.assert_called_once_with()
        self.assertEqual(self.out.name, "veto-v1-pair-once01")
        self.assertFalse(self.cpu or (self.out / "completed.json").exists())
        self.assertEqual(len(self.submissions), 1)
        cmd, script = self.submissions[0]
        self.assertTrue({"--parsable", "--no-requeue", "--cpus-per-task=1", "--mem=2048",
                         "--ntasks=1", "--nodes=1", "--time=00:10:00", "--job-name=veto-pair"} <= set(cmd))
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
        self.assertEqual(report.splitlines().count("P 40 19 0 0 0 0 0 0 0 0 0 0"), 28)
        self.assertIn("P 60 19 0 0 0 0 0 0 0 0 0 0", report)
        self.assertIn("VETO_PAIR ", report)
        self.assertIn("no_donor_contrast", report)
        self.assertNotIn("VETO_TOTALS", (self.out / "veto-54321.log").read_text())
        self.assertNotIn("private-", report)
        with self.assertRaisesRegex(SystemExit, "existing CPU attempt"):
            self.allocate()
        self.assertEqual((len(self.cpu), len(self.submissions)), (1, 1))

    def test_no_claim_on_cancel_or_second_probe_failure(self):
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("")
        with self.assertRaisesRegex(SystemExit, "not confirmed"):
            self.submit("VETO-ONCE")  # old confirmation is never valid
        self.probes.side_effect = [(70000, "123 python3\n"), SystemExit("duplicate Veto job")]
        with self.assertRaisesRegex(SystemExit, "duplicate Veto"):
            self.submit()
        self.assertFalse(self.out.exists() or self.submissions)

    def test_gate_metadata_and_new_sources(self):
        for name in ("pair_transfer.py", "pair_bank.py"):
            with patch.dict(self.payload, {"scripts/drivememdyn/veto/" + name: ""}):
                with self.assertRaisesRegex(SystemExit, "damaged source payload"):
                    self.submit()
        self.metadata.side_effect = SystemExit("score unavailable")
        with self.assertRaisesRegex(SystemExit, "score unavailable"):
            self.submit()
        self.assertFalse(self.out.exists() or self.submissions)

    def test_reject_score_size_drift(self):
        self.metadata.return_value["score_bytes"] += 1
        self.submit()
        with self.assertRaisesRegex(RuntimeError, "score size changed"):
            self.allocate()
        self.assertFalse((self.out / "completed.json").exists())

    def test_reject_incomplete_aggregate_display(self):
        self.submit()
        self.allocate()
        r = json.loads((self.out / "result.json").read_bytes())
        t = r["transfer"]
        for obj, change in ((t, dict(score_files=1179)), (t["all_centers"], dict(supported=550)),
                            (t, dict(by_prefix={})), (t["rules"], dict(good_baseline_pdm_gte=.9)),
                            (t["without_target_prefix"]["private-0"], dict(supported=531))):
            with patch.dict(obj, change), self.assertRaisesRegex(SystemExit, "scope"):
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
        self.accounting = "54321|veto-pair|PENDING|0:0|00:00:00\n"
        self.assertIn("NOT FINISHED", self.report())
        for row in ("", "123|veto-pair|COMPLETED|0:0|00:00:07", "54321|veto-v1|COMPLETED|0:0|00:00:07",
                    self.accounting * 2, "54321|veto-pair|FAILED|0:0|00:00:07",
                    "54321|veto-pair|COMPLETED|1:0|00:00:07"):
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
