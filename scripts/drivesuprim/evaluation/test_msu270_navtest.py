#!/usr/bin/env python3
"""Bounded stdlib synthetic engineering checks; no Slurm/CUDA/data access."""
import ast
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import msu270_navtest as task

HERE = Path(__file__).resolve().parent
SPLIT = HERE.parents[2] / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.tokens = {"%016x" % index for index in range(3)}
        self.paths = []
        for token in sorted(self.tokens):
            relative = "log/" + token + "/metric_cache.pkl"
            path = self.cache / relative
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic file, deliberately not a pickle")
            self.paths.append(task.OLD_PREFIX + relative)
        self.source = self.base / "metadata.csv"

    def write(self, rows, header="file_path"):
        with self.source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([header])
            writer.writerows(rows)

    def check(self, paths):
        self.write([[path] for path in paths])
        return task.remap_metadata(self.source, self.cache, self.tokens)

    def test_exact_mapping_preserves_source(self):
        header, mapping = self.check(self.paths)
        before = self.source.read_bytes()
        self.assertEqual(header, "file_path")
        self.assertEqual(set(mapping), self.tokens)
        self.assertTrue(all(Path(path).is_file() for path in mapping.values()))
        self.assertEqual(self.source.read_bytes(), before)

    def test_duplicate_raw_row(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check(self.paths + self.paths[:1])

    def test_duplicate_token_different_path(self):
        token = sorted(self.tokens)[0]
        extra = self.cache / "another_log" / token / "metric_cache.pkl"
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"synthetic")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check(self.paths + [task.OLD_PREFIX + "another_log/" + token + "/metric_cache.pkl"])

    def test_missing_and_extra_tokens(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check(self.paths[1:])
        token = "f" * 16
        path = self.cache / "log" / token / "metric_cache.pkl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"synthetic")
        with self.assertRaisesRegex(ValueError, "extra"):
            self.check(self.paths + [task.OLD_PREFIX + "log/" + token + "/metric_cache.pkl"])

    def test_missing_local_file(self):
        (self.cache / "log" / sorted(self.tokens)[0] / "metric_cache.pkl").unlink()
        with self.assertRaises(OSError):
            self.check(self.paths)

    def test_prefix_and_traversal_and_noncanonical(self):
        for bad in (
            self.paths[0].replace("/workspace/exp_v2/", "/workspace/other/"),
            self.paths[0].replace("/ori/", "/ori-escape/"),
            task.OLD_PREFIX + "../log/" + sorted(self.tokens)[0] + "/metric_cache.pkl",
            self.paths[0].replace("/log/", "//log/"),
            self.paths[0].replace("/log/", "/./log/"),
            self.paths[0].replace("/log/", "/log\\evil/"),
            self.paths[0].replace("/log/", "/log,evil/"),
            self.paths[0].replace("metric_cache.pkl", "predictions.pkl"),
        ):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                self.check([bad] + self.paths[1:])

    def test_malformed_rows_and_header(self):
        for rows, header in (([[]], "file_path"), ([["a", "b"]], "file_path"),
                             ([[self.paths[0]]], "")):
            self.write(rows, header)
            with self.assertRaises(ValueError):
                task.remap_metadata(self.source, self.cache, self.tokens)

    def test_symlink_escape(self):
        token = sorted(self.tokens)[0]
        path = self.cache / "log" / token / "metric_cache.pkl"
        path.unlink()
        outside = self.base / "outside.pkl"
        outside.write_bytes(b"synthetic")
        try:
            path.symlink_to(outside)
        except OSError:
            self.skipTest("Host does not permit creating symlinks")
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.check(self.paths)


class FullResultTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.code = self.run / "code"
        self.split = self.code / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
        self.split.parent.mkdir(parents=True)
        self.split.write_bytes(SPLIT.read_bytes())
        self.tokens = sorted(task.load_tokens(self.split))
        (self.run / "tokens.txt").write_text("\n".join(self.tokens) + "\n", encoding="utf-8")
        (self.run / "manifest.csv").write_text("synthetic engineering manifest\n", encoding="utf-8")
        task.save(self.run / "overrides.json", task.overrides(self.run))
        task.save(self.run / "provenance.json", dict(
            revision="synthetic-revision", job="synthetic-job", host="synthetic-host",
            protocol="synthetic engineering check only",
            frozen_sha256={str(path): task.sha(path) for path in (
                self.split, self.run / "tokens.txt", self.run / "manifest.csv",
                self.run / "overrides.json")}))
        for rank in range(4):
            task.save(self.run / ("rank-%d.json" % rank), dict(
                rank=rank, local_rank=rank, device=rank, world_size=4, seed=42, main_returned=True,
                revision="synthetic-revision", job="synthetic-job", host="synthetic-host",
                manifest_sha256=task.sha(self.run / "manifest.csv"),
                overrides_sha256=task.sha(self.run / "overrides.json")))
        (self.run / "output").mkdir()
        self.csv = self.run / "output/result.csv"
        self.rows = [[token, "True", "0.5", "0" if index == 0 else ""]
                     for index, token in enumerate(self.tokens)]
        self.rows.append(["average_all_frames", "True", "0.5", "0"])
        self.write_csv()

    def write_csv(self, fields=None):
        with self.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields or ["token", "valid", "score", "two_frame_extended_comfort"])
            writer.writerows(self.rows)

    def validate_summary(self):
        with redirect_stdout(io.StringIO()):
            task.summarize(self.csv, self.run / "tokens.txt")

    def mock_git(self, code, *args):
        self.assertEqual(code, self.code)
        if args == ("rev-parse", "HEAD"):
            return "synthetic-revision"
        if args == ("status", "--porcelain", "--untracked-files=all"):
            return ""
        self.fail("Unexpected git call: " + repr(args))

    def test_full12146_acceptance_no_gpu_import(self):
        with patch.object(task, "git", side_effect=self.mock_git), redirect_stdout(io.StringIO()):
            task.verify(self.run, self.code)
        accepted = task.read_json(self.run / "acceptance.json")
        self.assertEqual(accepted["scenes"], 12146)
        self.assertEqual(accepted["valid"], 12146)
        self.assertEqual(accepted["csv_sha256"], task.sha(self.csv))
        self.assertEqual(accepted["comfort"], {"available": 1, "no_neighbor_nan": 12145})
        self.assertTrue((self.run / "summary.txt").is_file())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("pytorch_lightning", sys.modules)

    def test_malformed_results_fail_shared_validator(self):
        original = [row[:] for row in self.rows]
        cases = ("duplicate", "missing", "extra", "invalid", "nan", "inf", "out_of_range",
                 "summary_mismatch", "summary_invalid", "summary_missing", "summary_duplicate")
        for case in cases:
            self.rows = [row[:] for row in original]
            if case == "duplicate":
                self.rows[1][0] = self.rows[0][0]
            elif case == "missing":
                del self.rows[0]
            elif case == "extra":
                self.rows[0][0] = "f" * 16
            elif case == "invalid":
                self.rows[0][1] = "False"
            elif case in ("nan", "inf", "out_of_range"):
                self.rows[0][2] = {"nan": "nan", "inf": "inf", "out_of_range": "1.1"}[case]
            elif case == "summary_mismatch":
                self.rows[-1][2] = "0.6"
            elif case == "summary_invalid":
                self.rows[-1][1] = "False"
            elif case == "summary_missing":
                self.rows.pop()
            elif case == "summary_duplicate":
                self.rows.append(self.rows[-1][:])
            self.write_csv()
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.validate_summary()

    def test_malformed_csv_columns(self):
        self.write_csv(["wrong", "valid", "score", "two_frame_extended_comfort"])
        with self.assertRaises(ValueError):
            self.validate_summary()

    def test_comfort_nan_allowed_but_available_count_positive(self):
        self.assertEqual(task.validate_comfort(self.csv)["available"], 1)
        self.rows[0][3] = "NaN"
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "No available"):
            task.validate_comfort(self.csv)

    def test_comfort_nonfinite_out_of_range_and_bad_aggregate(self):
        for value in ("inf", "-inf", "-0.1", "1.1", "garbage"):
            self.rows[0][3] = value
            self.write_csv()
            with self.subTest(value=value), self.assertRaises(ValueError):
                task.validate_comfort(self.csv)
        self.rows[0][3] = "0.8"
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "summary"):
            task.validate_comfort(self.csv)

    def test_missing_and_invalid_rank_evidence(self):
        path = self.run / "rank-2.json"
        valid = task.read_json(path)
        for key, value in (("rank", 1), ("local_rank", 1), ("device", 1), ("world_size", 2),
                           ("world_size", True), ("seed", 7), ("main_returned", False),
                           ("host", ""), ("job", "another-job"), ("revision", "another-rev"),
                           ("manifest_sha256", "bad"), ("overrides_sha256", None)):
            invalid = dict(valid)
            invalid[key] = value
            path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                task.validate_ranks(self.run)
        path.unlink()
        with self.assertRaises(ValueError):
            task.validate_ranks(self.run)

    def test_frozen_input_mutation_rejected(self):
        with patch.object(task, "git", side_effect=self.mock_git):
            task.check_frozen(self.run, self.code)
            with (self.run / "tokens.txt").open("a", encoding="utf-8") as stream:
                stream.write("ffffffffffffffff\n")
            with self.assertRaisesRegex(ValueError, "Frozen input changed"):
                task.check_frozen(self.run, self.code)

    def test_partial_overrides_rejected_even_with_updated_hash(self):
        path = self.run / "overrides.json"
        path.write_text(json.dumps(task.overrides(self.run) + ["train_test_split.scene_filter.max_scenes=64"]),
                        encoding="utf-8")
        provenance = task.read_json(self.run / "provenance.json")
        provenance["frozen_sha256"][str(path)] = task.sha(path)
        (self.run / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
        with patch.object(task, "git", side_effect=self.mock_git), self.assertRaisesRegex(ValueError, "config"):
            task.check_frozen(self.run, self.code)

    def test_wrong_revision_and_dirty_code_rejected(self):
        for git_result in ("wrong-revision", " M model.py"):
            with patch.object(task, "git", return_value=git_result), self.assertRaises(ValueError):
                task.check_frozen(self.run, self.code)

    def test_cli_and_lightning_reentry(self):
        environment = dict(MSU270_NAVTEST_RUN=str(self.run), NAVSIM_DEVKIT_ROOT=str(self.code))
        with patch.dict(os.environ, environment), patch.object(task, "run_evaluation") as execute:
            with patch.object(sys, "argv", ["task.py", "run"]):
                task.main()
            execute.assert_called_once_with(self.run.resolve(), self.code.resolve())
            execute.reset_mock()
            with patch.dict(os.environ, {"LOCAL_RANK": "1"}), patch.object(
                    sys, "argv", ["task.py"] + task.overrides(self.run.resolve())):
                task.main()
            execute.assert_called_once()
            with patch.object(sys, "argv", ["task.py", "max_scenes=64"]), self.assertRaises(ValueError):
                task.main()

    def test_exact_lightning221_hydra_reentry(self):
        environment = dict(MSU270_NAVTEST_RUN=str(self.run), NAVSIM_DEVKIT_ROOT=str(self.code))
        for rank in ("1", "2", "3"):
            # Match the exact public 2.2.1 _hydra_subprocess_cmd output, not just
            # the parent's argv (the old test missed these three appended args).
            suffix = [
                'hydra.run.dir="%s"' % (self.run.resolve() / "output"),
                "hydra.job.name=train_ddp_process_" + rank,
                "hydra.output_subdir=null",
            ]
            argv = ["task.py"] + task.overrides(self.run.resolve()) + suffix
            with patch.dict(os.environ, dict(environment, LOCAL_RANK=rank)), patch.object(
                    sys, "argv", argv), patch.object(task, "run_evaluation") as execute:
                task.main()
                execute.assert_called_once_with(self.run.resolve(), self.code.resolve(), suffix)
                for bad in (suffix[:-1], suffix + ["trainer.params.devices=2"],
                            [suffix[0], suffix[1], "hydra.output_subdir=other"]):
                    with patch.object(sys, "argv", ["task.py"] + task.overrides(self.run.resolve()) + bad):
                        with self.assertRaises(ValueError):
                            task.main()


class SourceTests(unittest.TestCase):
    def test_python39_grammar(self):
        for path in (HERE / "msu270_navtest.py", Path(__file__)):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))

    def test_bounded_full_split_argv(self):
        args = task.overrides(Path("/synthetic/run"))
        self.assertIn("train_test_split=navtest", args)
        self.assertIn("worker=sequential", args)
        self.assertIn("dataloader.params.num_workers=4", args)
        self.assertIn("agent.config.inference.save_pickle=false", args)
        self.assertFalse(any(".tokens=" in arg or ".log_names=" in arg for arg in args))
        self.assertLess(max(map(len, args)), 1000)

    def test_sbatch_contract(self):
        text = (HERE / "msu270_navtest.sbatch").read_text(encoding="utf-8")
        for flag in ("--nodes=1", "--ntasks=1", "--gres=gpu:4", "--cpus-per-task=20",
                     "--mem=128G", "--time=12:00:00", "--job-name=interactive"):
            self.assertIn("#SBATCH " + flag, text)
        self.assertNotIn("#SBATCH --nodelist", text)
        for guard in ("SLURM_SUBMIT_DIR", "flock -n", "10*1024*1024", "exit-code",
                      "git-status.txt", ' run\n', ' prepare\n', ' verify\n'):
            self.assertIn(guard, text)
        self.assertIn("msu270-navtest-%j.log", text)


@unittest.skipUnless(os.name == "posix", "Synthetic Bash harness requires POSIX")
class LauncherTests(unittest.TestCase):
    """Run the actual Bash body locally with fake CLI/runtime, never Slurm."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "root"
        self.runtime = self.root / "runtime"
        self.runtime.mkdir(parents=True)
        self.code = self.base / "code"
        entry = self.code / "scripts/drivesuprim/evaluation/msu270_navtest.py"
        entry.parent.mkdir(parents=True)
        entry.write_text("# synthetic stub entrypoint\n", encoding="utf-8")
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.executable(self.bin / "id", "echo pr0201")
        self.executable(self.bin / "git", """
case "$*" in
  'rev-parse --show-toplevel') pwd -P ;;
  'branch --show-current') printf '%s\n' "${STUB_BRANCH-DriveMemDyn}" ;;
  'status --porcelain --untracked-files=all') printf '%s' "${STUB_DIRTY:-}" ;;
  *) echo synthetic-revision ;;
esac
""")
        self.executable(self.bin / "lfs", """
if [[ "${STUB_QUOTA:-good}" == good ]]; then
  echo '/scratch 1 30000000 40000000'
else
  echo '/scratch 29999999 30000000 40000000'
fi
""")
        self.executable(self.bin / "nvidia-smi", "echo synthetic-GPU-inventory")
        self.executable(self.runtime / "envs/drivesuprim39/bin/python", """
mode="${@: -1}"
echo "STUB_PYTHON=$mode"
if [[ "$mode" == prepare ]]; then
  printf '{"synthetic_stub":true}\\n' > "$MSU270_NAVTEST_RUN/provenance.json"
fi
if [[ "$mode" == "${STUB_FAIL:-none}" ]]; then exit 7; fi
""")
        self.script = self.base / "launch.sbatch"
        text = (HERE / "msu270_navtest.sbatch").read_text(encoding="utf-8")
        self.script.write_text(text.replace(str(task.ROOT), str(self.root)), encoding="utf-8")
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        SLURM_JOB_ID="synthetic", SLURM_JOB_NAME="interactive",
                        SLURM_NNODES="1", SLURM_NTASKS="1", SLURM_CPUS_PER_TASK="20",
                        SLURM_SUBMIT_DIR=str(self.code))

    def executable(self, path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)

    def launch(self, **env):
        result = subprocess.run(["bash", str(self.script)], env=dict(self.env, **env),
                                capture_output=True, text=True, timeout=15)
        runs = list(self.runtime.glob("r34-navtest-synthetic.*"))
        self.assertEqual(len(runs), 1, result.stdout + result.stderr)
        run = runs[0]
        self.assertIn("RUN_DIR=" + str(run), result.stdout)
        self.assertEqual(int((run / "exit-code").read_text()), result.returncode)
        return result, run

    def test_normal_completion_artifacts(self):
        result, run = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FULL NAVTEST READY", result.stdout)
        self.assertIn("STUB_PYTHON=verify", (run / "run.log").read_text())
        self.assertEqual(task.read_json(run / "provenance.json"), {"synthetic_stub": True})
        for path in ("command.txt", "git-status.txt", "revision.txt", "environment.txt",
                     "quota-before.txt", "quota-after.txt", "gpus.csv"):
            self.assertTrue((run / path).is_file(), path)

    def test_run_failure_exit_code(self):
        result, run = self.launch(STUB_FAIL="run")
        self.assertEqual(result.returncode, 7)
        self.assertNotIn("STUB_PYTHON=verify", (run / "run.log").read_text())
        self.assertNotIn("FULL NAVTEST READY", result.stdout)

    def test_quota_and_dirty_gates(self):
        result, run = self.launch(STUB_QUOTA="small")
        self.assertEqual(result.returncode, 1)
        self.assertIn("less than 10 GiB", result.stdout)
        self.assertFalse((run / "environment.txt").exists())

    def test_dirty_gate(self):
        result, run = self.launch(STUB_DIRTY=" M model.py")
        self.assertEqual(result.returncode, 1)
        self.assertIn("model.py", (run / "git-status.txt").read_text())
        self.assertFalse((run / "quota-before.txt").exists())

    def test_detached_worktree(self):
        result, _ = self.launch(STUB_BRANCH="")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_wrong_branch_gate(self):
        result, run = self.launch(STUB_BRANCH="main")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((run / "quota-before.txt").exists())

    def test_concurrent_run_lock(self):
        import fcntl
        with (self.runtime / "r34-navtest-full.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result, _ = self.launch()
            self.assertEqual(result.returncode, 1)
            self.assertIn("another full navtest holds the lock", result.stdout)


if __name__ == "__main__":
    unittest.main()
