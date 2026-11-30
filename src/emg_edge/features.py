"""Classic time-domain sEMG features, computed per channel.

Order of the output vector is channel-major: for channel c the four features
sit at indices c*4 .. c*4+3 as [MAV, RMS, WL, ZC]. The C runtime in edge/src
implements exactly the same definitions.
"""

import numpy as np

from .config import N_CH, WIN, ZC_THR


def window_features(window: np.ndarray) -> np.ndarray:
    """window: (WIN, N_CH) -> feature vector of length N_CH * 4 (float32)."""
    x = np.asarray(window, dtype=np.float32)
    if x.shape != (WIN, N_CH):
        raise ValueError(f"expected window shape {(WIN, N_CH)}, got {x.shape}")

    diff = x[1:] - x[:-1]
    mav = np.abs(x).mean(axis=0)                       # mean absolute value
    rms = np.sqrt((x * x).mean(axis=0))                # root mean square
    wl = np.abs(diff).sum(axis=0) / WIN                # waveform length, normalised
    crossings = (x[:-1] * x[1:] < 0) & (np.abs(diff) >= ZC_THR)
    zc = crossings.sum(axis=0) / WIN                   # zero crossings, normalised

    return np.stack([mav, rms, wl, zc], axis=1).reshape(-1).astype(np.float32)


def windows_features(windows: np.ndarray) -> np.ndarray:
    """windows: (n, WIN, N_CH) -> (n, N_CH * 4)."""
    return np.stack([window_features(w) for w in windows]).astype(np.float32)
