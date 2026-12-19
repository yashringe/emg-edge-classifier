"""Training-time augmentation for electrode failure.

A worn device loses electrodes: a cable breaks or a pad lifts off the skin,
and that channel reads close to zero. A model trained only on intact windows
can then fail badly (on the synthetic data, one dead channel dropped accuracy
to 36%). Adding copies of the training windows with one random channel set to
zero teaches the model not to depend on any single channel.
"""

import numpy as np


def with_channel_dropout(windows: np.ndarray, labels: np.ndarray, copies: int,
                         seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the original windows plus `copies` sets in which one random
    channel per window is zeroed. windows: (n, WIN, n_ch)."""
    if copies < 0:
        raise ValueError("copies must not be negative")
    rng = np.random.default_rng(seed)
    n, _, n_ch = windows.shape
    xs = [windows]
    ys = [labels]
    for _ in range(copies):
        dropped = windows.copy()
        channels = rng.integers(0, n_ch, size=n)
        dropped[np.arange(n), :, channels] = 0.0
        xs.append(dropped)
        ys.append(labels)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)
