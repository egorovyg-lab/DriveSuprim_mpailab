"""H1.2 A: own history only, after pinned load_cache and CPU alignment checks."""
import numpy as np


def history_features(metadata, features):
    """Pool cached normalized patches once per frame. No learned statistics here."""
    frames, centers = metadata["frames"], metadata["centers"]
    if (features.ndim != 4 or features.shape[:2] != (len(frames), 512)
            or features.shape[2]*features.shape[3] != 1024 or features.dtype != np.float32):
        raise ValueError("Expected H1 FP32 maps with 512 channels and 1024 patches")
    rows = np.asarray([c["frame_rows"] for c in centers])
    if (rows.shape != (len(centers), 11) or rows.dtype.kind not in "iu"
            or rows.min() < 0 or rows.max() >= len(frames)):
        raise ValueError("Invalid history indices")
    # spatial_rows divided each unit patch by sqrt(1024); undo that constant.
    # Stream the memmap, never materialize [centers, 11, C, H, W].
    pooled = np.empty((len(frames), 512), dtype=np.float32)
    for i, frame in enumerate(features):
        pooled[i] = frame.mean(axis=(1, 2), dtype=np.float64) * 32
    ego = np.asarray([f["ego_dynamic_state"] for f in frames], dtype=np.float32)
    command = np.asarray([frames[i]["driving_command"] for i in rows[:, -1]], dtype=np.float32)
    if ego.shape != (len(frames), 4) or command.shape != (len(centers), 4):
        raise ValueError("Invalid motion or command width")
    x = np.concatenate((pooled[rows].reshape(len(rows), -1),
                        ego[rows].reshape(len(rows), -1), command), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite history")
    return x
