"""Synthetic, CPU only. Use the actual pinned H1 projection, no downloads."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import preflight as pre


def setUpModule():
    global stage
    temp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    dest = Path(temp.name) / "scripts/drivememdyn/data_astra"
    (dest / "h1").mkdir(parents=True)
    git = ["git", "-C", str(pre.HERE.parents[2])]
    tree = pre.e7.REF_REV + ":scripts/drivememdyn/data_astra"
    names = subprocess.check_output(git + ["ls-tree", "--name-only", tree], text=True)
    for name in names.splitlines() + ["h1/gpu_stage.py"]:
        if name.endswith(".py"):
            (dest / name).write_bytes(subprocess.check_output(git + ["show", tree + "/" + name]))
    sys.path.insert(0, str(dest / "h1"))
    import gpu_stage as stage


def inputs(start, vehicle):
    prefix = "2021.01.01.00.00.00_veh-" + vehicle
    log = prefix + "_00000_00100"
    frames, files = {}, {}
    for i in range(12):
        token = "%016x" % (start + i)
        paths = [log + "/" + cam + "/" + token + ".jpg"
                 for cam in ("CAM_L0", "CAM_F0", "CAM_R0")]
        frames[token] = dict(token=token, log_name=log, session_id=prefix, index=i,
                             timestamp_us=500000*i, map_name="city", driving_command=[0, 1, 0, 0],
                             ego_dynamic_state=[1., 0., 0., 0.], camera_paths=paths)
        for path in paths:
            files["inputs/photos/" + path] = dict(size=1, sha256="a"*64)
    ids = list(frames)[:11]
    h = dict(token=ids[-1], log_name=log, session_id=prefix, timestamp_us=5000000, frame_ids=ids)
    return {ids[-1]: h}, frames, files


class FrozenTest(unittest.TestCase):
    def test_selects_five_seconds_only(self):
        data = inputs(100, "01")
        view = pre.project(stage, *data)
        self.assertEqual((len(view["frames"]), len(view["photos"])), (11, 33))
        self.assertNotIn("map_name", view["frames"][0])
        self.assertEqual(view["centers"][0]["command"], "forward")
        data[1][next(iter(data[1]))]["label"] = 1
        with self.assertRaisesRegex(ValueError, "Non-observation"):
            pre.project(stage, *data)

    def test_split_and_support(self):
        old = dict(centers=[], frames=[])
        for i in range(5):
            view = pre.project(stage, *inputs(100*i, "0"+str(i)))
            for key in old:
                old[key].extend(view[key])
        new = pre.project(stage, *inputs(600, "10"))
        self.assertEqual(pre.split(old, new)["cross_pairs"], 5)
        for start, vehicle, error in [(600, "01", "prefix"), (0, "20", "center"),
                                      (1, "20", "frame")]:
            with self.assertRaisesRegex(ValueError, error):
                pre.split(old, pre.project(stage, *inputs(start, vehicle)))
        old["centers"].pop()
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            pre.split(old, new)


if __name__ == "__main__":
    unittest.main()
