"""Inference with float32 or dequantised int8 weights, plus the unknown-class rule.

A window is labelled UNKNOWN when its top softmax probability is below the
confidence threshold. A prosthetic should hold still rather than act on a
guess, so this is the safe default.
"""

from __future__ import annotations

import numpy as np

from .config import CONF_THR, UNKNOWN
from .export import QuantizedModel
from .mlp import MLP, _softmax
from .quantize import dequantize


class Predictor:
    def __init__(self, W1, b1, W2, b2, mean, std, conf_thr: float = float(CONF_THR)):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.mean, self.std = mean, std
        self.conf_thr = conf_thr

    @classmethod
    def from_mlp(cls, mlp: MLP) -> "Predictor":
        return cls(mlp.W1, mlp.b1, mlp.W2, mlp.b2, mlp.mean, mlp.std)

    @classmethod
    def from_quantized(cls, m: QuantizedModel) -> "Predictor":
        return cls(dequantize(m.q1, m.s1), m.b1, dequantize(m.q2, m.s2), m.b2,
                   m.mean, m.std, m.conf_thr)

    def logits(self, features: np.ndarray) -> np.ndarray:
        x = ((features - self.mean) / self.std).astype(np.float32)
        h = np.maximum(x @ self.W1.T + self.b1, 0.0)
        return (h @ self.W2.T + self.b2).astype(np.float32)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (labels, probabilities). Labels are UNKNOWN when below threshold.

        Rows whose features or logits are not finite (NaN or infinity in the
        signal) are UNKNOWN with all probabilities 0, matching the C runtime.
        """
        with np.errstate(invalid="ignore", over="ignore"):
            logits = self.logits(features)
            bad = ~np.isfinite(logits).all(axis=1)
            safe = np.where(bad[:, None], 0.0, logits).astype(np.float32)
            probs = _softmax(safe)
        probs[bad] = 0.0
        labels = probs.argmax(axis=1).astype(np.int64)
        labels[(probs.max(axis=1) < self.conf_thr) | bad] = UNKNOWN
        return labels, probs
