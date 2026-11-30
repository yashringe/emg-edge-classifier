"""Synthetic sEMG windows for development and CI.

This is NOT real muscle data. Each gesture has a characteristic pattern of
channel activity, with random gain per window and channel, smoothed noise and
baseline noise. It exists so the whole pipeline (train, quantise, export,
verify on the C side) can run in CI without lab data or hardware. Real
recordings can be substituted by providing arrays of the same shape.
"""

import numpy as np

from .config import GESTURES, N_CH, WIN

# Rows: gestures in GESTURES order. Columns: channels. Values: relative activity.
PROFILES = np.array(
    [
        [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],  # rest
        [0.90, 0.80, 0.70, 0.60, 0.20, 0.10, 0.10, 0.20],  # fist
        [0.20, 0.10, 0.10, 0.30, 0.80, 0.90, 0.70, 0.60],  # open
        [0.10, 0.60, 0.90, 0.40, 0.10, 0.20, 0.50, 0.80],  # pinch
        [0.60, 0.20, 0.10, 0.80, 0.90, 0.40, 0.10, 0.30],  # wrist_flex
    ],
    dtype=np.float32,
)
assert PROFILES.shape == (len(GESTURES), N_CH)

OVERLAP = 0.45  # 1.0 = distinct gestures, lower = more overlap between classes

_SMOOTH = np.array([0.25, 0.5, 0.25], dtype=np.float32)


def make_windows(n_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (windows, labels): windows has shape (n, WIN, N_CH), float32."""
    rng = np.random.default_rng(seed)
    # Pull each gesture toward the average pattern so classes overlap, as real
    # recordings do. Without this the synthetic task is trivially separable.
    profiles = OVERLAP * PROFILES + (1.0 - OVERLAP) * PROFILES.mean(axis=0)
    total = n_per_class * len(GESTURES)
    windows = np.empty((total, WIN, N_CH), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)

    i = 0
    for label in range(len(GESTURES)):
        for _ in range(n_per_class):
            gain = profiles[label] * rng.uniform(0.6, 1.4, size=N_CH) * rng.uniform(0.8, 1.2)
            raw = rng.standard_normal((WIN, N_CH)).astype(np.float32)
            smooth = np.stack(
                [np.convolve(raw[:, c], _SMOOTH, mode="same") for c in range(N_CH)], axis=1
            )
            baseline = rng.normal(0.0, 0.01, size=(WIN, N_CH)).astype(np.float32)
            windows[i] = (gain.astype(np.float32) * smooth + baseline).astype(np.float32)
            labels[i] = label
            i += 1

    order = rng.permutation(total)
    return windows[order], labels[order]
