"""Synthetic engineering checks; no checkpoint, dataset or scorer required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from navsim.agents.drivememdyn.temporal_memory import TemporalMemoryBuffer


class TemporalMemoryTest(unittest.TestCase):
    def setUp(self):
        self.memory = TemporalMemoryBuffer(map_shape=(2, 2, 3))

    def push(self, index, log="a", timestamp=None):
        self.memory.append(log, index * 500_000 if timestamp is None else timestamp,
                           torch.full((2, 2, 3), float(index)), torch.arange(8.) + index)

    def test_slide_and_snapshots(self):
        for i in range(65):
            self.push(i)
            for seconds in (5, 10, 15, 20):
                self.assertEqual(self.memory.ready(seconds), i >= 2 * seconds)
        self.assertEqual(len(self.memory), 41)
        for seconds in (5, 10, 15, 20):
            ctx = self.memory.snapshot(seconds)
            indices = list(range(64 - 2 * seconds, 65))
            self.assertTrue(ctx.ready)
            self.assertEqual(ctx.timestamps, tuple(i * 500_000 for i in indices))
            self.assertEqual(ctx.visual_features[:, 1, 0, 2].tolist(), indices)
            self.assertEqual(ctx.ego_status[:, 4].tolist(), [i + 4 for i in indices])
        ctx.visual_features.zero_()
        self.assertEqual(self.memory.snapshot().visual_features[-1, 0, 0, 0], 64)

    def test_five_second_buffer(self):
        self.memory = TemporalMemoryBuffer(5, map_shape=(2, 2, 3))
        for i in range(10):
            self.push(i, timestamp=i * 510_000)
        self.assertFalse(self.memory.ready())
        self.assertEqual(len(self.memory.snapshot().timestamps), 10)
        self.push(10, timestamp=5_100_000)
        self.assertTrue(self.memory.snapshot().ready)
        self.push(11, timestamp=5_610_001)
        self.assertEqual(len(self.memory), 11)
        self.assertEqual(self.memory.snapshot().timestamps[0], 510_000)
        self.assertFalse(self.memory.ready())
        with self.assertRaises(ValueError):
            self.memory.snapshot(10)
        self.push(14)
        self.assertEqual(self.memory.snapshot().timestamps, (7_000_000,))
        self.memory.reset()
        self.assertFalse(self.memory.ready())
        with self.assertRaises(RuntimeError):
            self.memory.snapshot()

    def test_gaps_boundaries_and_reset(self):
        with self.assertRaises(RuntimeError):
            self.memory.snapshot()
        for i in range(22):
            self.push(i)
        self.push(23)
        self.assertEqual(len(self.memory), 1)
        self.assertFalse(self.memory.ready(10))
        self.push(0, log="b")
        self.assertEqual(self.memory.snapshot().timestamps, (0,))
        self.memory.reset()
        self.assertEqual(len(self.memory), 0)

    def test_time_tolerance(self):
        for i in range(21):
            self.push(i, timestamp=i * 505_000)
        self.assertTrue(self.memory.ready(10))
        self.push(21, timestamp=21 * 505_000 + 1)
        self.assertFalse(self.memory.ready(10))
        self.assertEqual(len(self.memory), 22)

    def test_bad_frame_does_not_change_prefix(self):
        self.push(1)
        for i in (0, 1):
            with self.assertRaises(ValueError):
                self.push(i)
        for bad in (torch.zeros(7), torch.full((8,), float("nan")), torch.zeros(8).double()):
            with self.assertRaises(ValueError):
                self.memory.append("a", 1_000_000, torch.zeros(2, 2, 3), bad)
        self.assertEqual(self.memory.snapshot().timestamps, (500_000,))
        with self.assertRaises(ValueError):
            TemporalMemoryBuffer(10).snapshot(20)

    def test_detach_ownership_and_future_invariance(self):
        x = torch.ones(2, 2, 3, requires_grad=True)
        s = torch.ones(8, requires_grad=True)
        self.memory.append("a", 0, x, s)
        with torch.no_grad():
            x.zero_()
            s.zero_()
        prefix = self.memory.snapshot()
        self.assertFalse(prefix.visual_features.requires_grad)
        self.assertFalse(prefix.ego_status.requires_grad)
        for i in range(1, 50):
            self.push(i)
        self.assertTrue(prefix.visual_features.eq(1).all())
        self.assertTrue(prefix.ego_status.eq(1).all())
        self.assertEqual(prefix.timestamps, (0,))

    def test_passive_capture_and_cleanup(self):
        backbone = torch.nn.Conv2d(3, 2, 1).eval()
        x = torch.randn(1, 3, 2, 3)
        status = torch.arange(8.)
        expected = backbone(x)
        with self.memory.capture(backbone, "a", 0, status):
            actual = backbone(x)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(self.memory.snapshot().visual_features, expected))
        for calls in (0, 2):
            with self.assertRaises(RuntimeError):
                with self.memory.capture(backbone, "a", 500_000, status):
                    for _ in range(calls):
                        backbone(x)
        with self.assertRaisesRegex(RuntimeError, "downstream"):
            with self.memory.capture(backbone, "a", 500_000, status):
                backbone(x)
                raise RuntimeError("downstream")
        self.assertEqual(len(backbone._forward_hooks), 0)
        self.assertEqual(len(self.memory), 1)

    def test_three_camera_observation(self):
        from PIL import Image
        from scripts.drivememdyn.replay_temporal import observation

        with TemporaryDirectory() as tmp:
            frame = {"cams": {}, "driving_command": [0, 1, 0, 0],
                     "ego_dynamic_state": [8, 2, -1, 0.5]}
            for name, value in zip(("CAM_L0", "CAM_F0", "CAM_R0"), (30, 80, 140)):
                rel = name + ".jpg"
                Image.new("RGB", (1920, 1080), (value,) * 3).save(Path(tmp) / rel)
                frame["cams"][name] = {"data_path": rel}
            panorama, status = observation(frame, Path(tmp), torch.from_numpy, "cpu")
            self.assertEqual(tuple(panorama.shape), (1, 512, 2048, 3))
            self.assertEqual(panorama[0, 10, [10, 1024, 2040], 0].tolist(), [30, 80, 140])
            self.assertEqual(status.tolist(), [0, 1, 0, 0, 8, 2, -1, 0.5])
            frame["cams"]["CAM_F0"]["data_path"] = "../bad.jpg"
            with self.assertRaises(ValueError):
                observation(frame, Path(tmp), torch.from_numpy, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_r34_size_replay_cuda(self):
        from scripts.drivememdyn import replay_temporal as demo

        class FakeTeacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._backbone = FakeBackbone()

            def forward(self, inputs):
                feature = self._backbone(inputs["camera_feature"][0])
                return {"patch_token": feature, "final_traj": feature[:, :1, :1, :1]}

        class FakeBackbone(torch.nn.Module):
            def forward(self, image, **kwargs):
                return image.expand(1, 512, 16, 64)

        def fake_observation(frame, sensors, transform, device):
            return torch.tensor(float(frame["token"]), device=device), torch.ones(8, device=device)

        frames = [dict(timestamp=i * 500_000, token=i) for i in range(45)]
        frames.append(dict(timestamp=25_000_000, token=45))
        with patch.object(demo, "observation", fake_observation):
            counts = demo.replay(FakeTeacher().eval(), None, frames, None, {0, 20, 30, 40, 44, 45},
                                 "synthetic", torch.device("cuda:0"))
        self.assertEqual(counts, (46, 1, 6, 4, 3, 2))


if __name__ == "__main__":
    unittest.main()
