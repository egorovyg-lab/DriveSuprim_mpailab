"""Causal R34 history. One owner per ordered raw-frame stream, not per Scene."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass(frozen=True)
class TemporalContext:
    """Independent, oldest-first snapshot. Timestamps are integer microseconds."""

    visual_features: torch.Tensor  # [T, 512, 16, 64]
    ego_status: torch.Tensor  # [T, 8]: command, velocity, acceleration
    timestamps: Tuple[int, ...]
    ready: bool


class TemporalMemoryBuffer:
    """Store unprojected maps, never predictions, poses or future targets.

    Append once per raw observation, including non-query frames. A log boundary
    or a gap starts a new prefix. Reordered input is a caller error, not a way
    to reconstruct history. Call reset() before replaying the same log.
    """

    WINDOWS = (5, 10, 15, 20)

    def __init__(self, seconds: int = 20, *, map_shape=(512, 16, 64)):
        if seconds not in self.WINDOWS:
            raise ValueError(f"Expected buffer seconds in {self.WINDOWS}")
        self.seconds = int(seconds)
        self.map_shape = tuple(map_shape)
        self._frames = deque(maxlen=2 * self.seconds + 1)
        self._log = None

    def __len__(self):
        return len(self._frames)

    def reset(self):
        self._frames.clear()
        self._log = None

    def _length(self, seconds):
        seconds = self.seconds if seconds is None else seconds
        if seconds not in self.WINDOWS or seconds > self.seconds:
            raise ValueError("Window must fit in the configured buffer")
        return 2 * int(seconds) + 1

    def ready(self, seconds: Optional[int] = None) -> bool:
        n = self._length(seconds)
        if len(self) < n:
            return False
        elapsed = self._frames[-1][0] - self._frames[-n][0]
        return abs(elapsed - (n - 1) * 500_000) <= 100_000

    @torch.no_grad()
    def append(self, log: str, timestamp_us: int, visual: torch.Tensor, status: torch.Tensor):
        """Take ownership of copies, not views of model outputs or their graphs."""
        if not log or not isinstance(timestamp_us, int) or isinstance(timestamp_us, bool):
            raise ValueError("Expected log ID and integer timestamp in microseconds")
        if visual.shape != self.map_shape or status.shape != (8,):
            raise ValueError(f"Unexpected visual/status shapes: {visual.shape}, {status.shape}")
        if visual.device != status.device or visual.dtype != torch.float32 or status.dtype != torch.float32:
            raise ValueError("Expected FP32 visual and status on the same device")
        boundary = log != self._log
        if not boundary:
            dt = timestamp_us - self._frames[-1][0]
            if dt <= 0:
                raise ValueError("Duplicate or unordered raw frame")
            boundary = not 450_000 <= dt <= 550_000
            if not boundary and visual.device != self._frames[-1][1].device:
                raise ValueError("A continuous stream cannot switch devices")
        if not (torch.isfinite(visual).all() & torch.isfinite(status).all()).item():
            raise ValueError("Non-finite visual or ego status")
        frame = (timestamp_us, visual.detach().clone(), status.detach().clone())
        if boundary:
            self.reset()
        self._log = log
        self._frames.append(frame)

    def snapshot(self, seconds: Optional[int] = None) -> TemporalContext:
        """Materialize only on demand; during warm-up return the unpadded prefix."""
        n = self._length(seconds)
        if not self._frames:
            raise RuntimeError("No observations yet")
        times, maps, statuses = zip(*list(self._frames)[-n:])
        return TemporalContext(torch.stack(maps), torch.stack(statuses), times, self.ready(seconds))

    @contextmanager
    def capture(self, backbone: torch.nn.Module, log: str, timestamp_us: int, status: torch.Tensor):
        """Observe exactly one successful single-frame teacher forward, before projection."""
        if backbone.training:
            raise ValueError("Capture requires an eval backbone")
        outputs = []

        def observe(module, args, output):
            if output.shape != (1, *self.map_shape):
                raise ValueError("Expected a single R34 feature map with batch dimension")
            outputs.append(output.detach())

        handle = backbone.register_forward_hook(observe)
        try:
            yield
        finally:
            handle.remove()
        if len(outputs) != 1:
            raise RuntimeError(f"Expected one backbone call, got {len(outputs)}")
        self.append(log, timestamp_us, outputs[0][0], status)
