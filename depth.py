"""Center-preserving depth views and scoring. No learned parameters."""

import numpy as np

# (spacing in native planes, displacement from z=32, depth filter)
VIEWS = {
    "step2": (2, 0, 1),
    "step3": (3, 0, 1),
    "step4": (4, 0, 1),
    "minus": (4, -4, 1),
    "plus": (4, 4, 1),
    "box": (4, 0, 4),
    "box_minus": (4, -4, 4),
    "box_plus": (4, 4, 4),
    "center": (1, 0, 1),
    "smooth": (4, 0, 5),
}
GROUPS = {
    "mixed": ("step2", "step3", "step4"),
    "shift": ("minus", "plus", "step4"),
    "box_shift": ("box_minus", "box_plus", "box"),
}


def spatial_sum(raw):
    """Sum non-overlapping 4 x 4 cells without rounding. Input order ZYX."""
    if raw.ndim != 3 or raw.shape[0] != 65 or raw.dtype != np.uint8:
        raise ValueError("Expected a native 65-plane uint8 surface")
    _, h, w = raw.shape
    return (
        raw[:, : h // 4 * 4, : w // 4 * 4]
        .reshape(65, h // 4, 4, w // 4, 4)
        .sum((2, 4), dtype=np.uint16)
    )


def sample(sums, view):
    """Convert spatial sums to one uint8 view. Clamp out-of-range controls."""
    if sums.ndim != 3 or sums.shape[0] != 65 or sums.dtype != np.uint16:
        raise ValueError("Expected 65 planes of uint16 spatial sums")
    step, offset, filter_size = VIEWS[view]
    centers = 32 + offset + step * np.arange(-8, 9)
    if filter_size == 1:
        return np.rint(sums[centers.clip(0, 64)].astype(np.float32) / 16).astype(
            np.uint8
        )
    result = np.empty((17, *sums.shape[1:]), dtype=np.uint8)
    for i, z in enumerate(centers):
        if filter_size == 4:
            ids = np.clip(np.arange(z - 1, z + 3), 0, 64)
            scaled = sums[ids].sum(0, dtype=np.uint16).astype(np.float32) / 64
        else:
            a, b, c, d, e = sums[np.clip(np.arange(z - 2, z + 3), 0, 64)]
            scaled = (a + e + 2 * (b + c + d)).astype(np.float32) / 128
        result[i] = np.rint(scaled)
    return result


def anchors(shape, mask=None):
    """128-square windows at stride 64, with one final edge-aligned window."""

    def starts(n):
        if n < 128:
            raise ValueError("At least 128 samples per spatial axis required")
        return [*range(0, n - 128, 64), n - 128]

    return [
        (r, c)
        for r in starts(shape[0])
        for c in starts(shape[1])
        if mask is None or mask[r : r + 128, c : c + 128].any()
    ]


def precision_metrics(target, score):
    """Non-interpolated AP, best F0.5 and recall at precision >= 0.8. Group ties."""
    y = np.asarray(target, dtype=bool).ravel()
    p = np.asarray(score, dtype=np.float32).ravel()
    if len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Scores must be finite and aligned with labels")
    if not y.any():
        return (float("nan"),) * 3
    order = np.argsort(-p, kind="stable")
    end = np.flatnonzero(np.r_[p[order][:-1] != p[order][1:], True])
    tp = np.cumsum(y[order])[end]
    precision = tp / (end + 1)
    recall = tp / tp[-1]
    ap = np.diff(recall, prepend=0) @ precision
    f = np.max(1.25 * tp / (end + 1 + 0.25 * tp[-1]))
    return float(ap), float(f), float(recall[precision >= 0.8].max(initial=0))
