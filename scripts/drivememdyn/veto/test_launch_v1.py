"""Veto account probes only. No server, filesystem changes or Slurm calls."""
import subprocess
import unittest
from unittest.mock import patch

from scripts.drivememdyn.veto import launch_v1 as launch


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
            ("squeue", "-h", "-u", "87654", "-o", "%i %T"),
        ])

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
            ("squeue", (0, "123 RUNNING\n", ""), "active"),
            ("lfs", (1, "", ""), "lfs UID probe"),
        ):
            with self.subTest(reason=reason), patch.dict(self.outputs, {tool: reply}):
                with self.assertRaisesRegex(SystemExit, reason):
                    launch.user_checks()
