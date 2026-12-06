"""Bounded synthetic engineering checks; no CUDA, Hydra or model dependencies.

Run: python3 scripts/drivesuprim/evaluation/test_navsim_v2_reproduction.py
On Windows set BASH_EXE to the Git Bash executable.
"""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("summary", HERE / "summarize_navsim_v2.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def bash_path(path):
    value = str(path).replace("\\", "/")
    if len(value) > 1 and value[1] == ":":
        return "/" + value[0].lower() + value[2:]
    return value


def write_unix(path, text):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


class SummaryTests(unittest.TestCase):
    def test_strict_summary(self):
        tokens = sorted(summary.load_tokens(summary.DEFAULT_TOKENS))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scores.csv"
            rows = [{"token": token, "valid": "True", "score": "0.83"} for token in tokens]
            rows.append({"token": "average_all_frames", "valid": "True", "score": "0.83"})

            def check(name, changed, ok=False):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["token", "valid", "score"])
                    writer.writeheader()
                    writer.writerows(changed)
                result = subprocess.run(
                    [sys.executable, str(HERE / "summarize_navsim_v2.py"), str(path)],
                    capture_output=True, text=True,
                )
                print(f"summary {name}: exit={result.returncode}\n{result.stdout}{result.stderr}", end="")
                self.assertEqual(result.returncode, 0 if ok else 1)

            check("complete", rows, ok=True)
            check("missing", rows[1:])
            check("duplicate", rows + [rows[0]])
            for name, updates in (
                ("failed", {"valid": "False"}),
                ("nan", {"score": "nan"}),
                ("range", {"score": "1.01"}),
                ("unexpected", {"token": "0000000000000000"}),
            ):
                changed = [dict(row) for row in rows]
                changed[0].update(updates)
                check(name, changed)
            check("missing-summary", rows[:-1])
            check("duplicate-summary", rows + [rows[-1]])
            check("wrong-aggregate", rows[:-1] + [dict(rows[-1], score="0.82")])
            token_file = Path(temp) / "tokens.txt"
            token_file.write_text("\n".join(tokens), encoding="utf-8")
            self.assertEqual(summary.load_tokens(token_file), set(tokens))
            token_file.write_text("\n".join(tokens[1:]), encoding="utf-8")
            with self.assertRaises(ValueError):
                summary.load_tokens(token_file)


class LauncherTests(unittest.TestCase):
    def test_dispatch_and_guards(self):
        bash = os.environ.get("BASH_EXE") or shutil.which("bash")
        if not bash:
            self.skipTest("Bash unavailable; set BASH_EXE")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ("exp/models", "exp/metric_cache/test/ori",
                              "data/navsim_logs/test", "data/sensor_blobs/test",
                              "maps", "traj_final", "navsim/planning/script", "bin"):
                (root / directory).mkdir(parents=True, exist_ok=True)
            checkpoint = root / "exp/models/r34.ckpt"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            (root / "traj_final/test_8192_kmeans.npy").write_bytes(b"stub")
            # Substitute hash ONLY in a disposable copy, never in the real wrapper.
            wrapper = root / "reproduce_navsim_v2.sh"
            write_unix(wrapper, (HERE / wrapper.name).read_text().replace(
                "73db58e4ed4353f2238623f11c9ab409cf02470929a585a1b425266077d52a21",
                hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
            shutil.copyfile(HERE / "eval_file_epdms.sh", root / "eval_file_epdms.sh")
            (root / "torch.py").write_text(
                "import os\n__version__ = 'synthetic'\n"
                "class cuda:\n"
                "    @staticmethod\n"
                "    def device_count(): return int(os.environ.get('TEST_GPUS', '2'))\n"
                "    @staticmethod\n"
                "    def is_available(): return True\n", encoding="utf-8")
            runner = root / "navsim/planning/script/run_pdm_score_one_stage_gpu_ssl.py"
            runner.write_text(
                "import json, os, sys\n"
                "if os.environ.get('TEST_CONFIG_FAIL'): sys.exit(7)\n"
                "with open(os.environ['TEST_ARGS'], 'w') as f: json.dump(sys.argv[1:], f)\n",
                encoding="utf-8")
            shim = root / "bin/python3"
            write_unix(shim, f'#!/usr/bin/env bash\nexec "{bash_path(sys.executable)}" "$@"\n')
            shim.chmod(0o755)
            env = dict(os.environ, NAVSIM_DEVKIT_ROOT=bash_path(root),
                       NAVSIM_EXP_ROOT=bash_path(root / "exp"),
                       OPENSCENE_DATA_ROOT=bash_path(root / "data"),
                       NUPLAN_MAPS_ROOT=bash_path(root / "maps"),
                       PYTHONPATH=str(root), TEST_ARGS=str(root / "args.json"),
                       TMPDIR=bash_path(root / "tmp"), RAY_TMPDIR=bash_path(root / "tmp/ray"),
                       GPUS_PER_NODE="2")
            env["PATH"] = str(root / "bin") + os.pathsep + os.environ["PATH"]

            def launch(name, mode="check", overrides=None, ok=False):
                (root / "args.json").unlink(missing_ok=True)
                result = subprocess.run(
                    [bash, bash_path(wrapper), mode, "models", "r34"],
                    env=dict(env, **(overrides or {})), capture_output=True, text=True,
                )
                print(f"launcher {name}: exit={result.returncode}\n{result.stdout}{result.stderr}", end="")
                self.assertEqual(result.returncode == 0, ok)
                if not ok:
                    self.assertFalse((root / "args.json").exists())
                return json.loads((root / "args.json").read_text()) if ok else []

            args = launch("check-stub", ok=True)
            self.assertEqual(args[-2:], ["--cfg", "job"])
            self.assertIn("++trainer.params.devices=2", args)
            self.assertIn("agent.config.inference.model=teacher", args)
            self.assertIn("agent.config.refinement.num_refinement_stage=1", args)
            self.assertIn("agent.config.refinement.stage_layers=3", args)
            self.assertIn("agent.config.refinement.topks=256", args)
            self.assertIn("scorer.config.human_penalty_filter=true", args)
            for metric, weight in (("progress", 5), ("ttc", 5), ("lane_keeping", 2),
                                   ("history_comfort", 2), ("two_frame_extended_comfort", 2)):
                self.assertIn(f"scorer.config.{metric}_weight={weight}.0", args)
            self.assertIn(f"agent.checkpoint_path={checkpoint.as_posix()}",
                          [arg.replace("\\", "/") for arg in args])
            self.assertNotIn("--cfg", launch("run-stub", mode="run", ok=True))
            launch("one-visible-GPU", overrides={"TEST_GPUS": "1"})
            launch("one-requested-GPU", overrides={"GPUS_PER_NODE": "1"})
            launch("missing-env", overrides={"NUPLAN_MAPS_ROOT": ""})
            launch("composition-failure-stub", overrides={"TEST_CONFIG_FAIL": "1"})
            launch("missing-data-path", overrides={"OPENSCENE_DATA_ROOT": bash_path(root / "absent")})
            checkpoint.write_bytes(b"corrupt")
            launch("wrong-checkpoint")


if __name__ == "__main__":
    unittest.main(verbosity=2)
