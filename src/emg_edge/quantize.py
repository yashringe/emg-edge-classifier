"""Weight-only int8 quantisation (symmetric, one scale per layer).

Weights are stored as int8 and multiplied by a float scale at run time. This
shrinks the model about four times. Activations stay float32, so this is not
a full integer pipeline; the README says so.
"""

import numpy as np


def quantize_weights(w: np.ndarray) -> tuple[np.ndarray, np.float32]:
    scale = np.float32(max(float(np.abs(w).max()), 1e-12) / 127.0)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize(q: np.ndarray, scale: np.float32) -> np.ndarray:
    return (q.astype(np.float32) * scale).astype(np.float32)
