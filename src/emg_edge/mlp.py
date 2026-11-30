"""A small multilayer perceptron in NumPy: one hidden ReLU layer, softmax output.

Kept deliberately simple so every operation can be reproduced exactly in C.
Training uses minibatch SGD with momentum and a fixed seed, so results are
repeatable on the same machine.
"""

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


class MLP:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((n_hidden, n_in)) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b1 = np.zeros(n_hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((n_out, n_hidden)) * np.sqrt(2.0 / n_hidden)).astype(np.float32)
        self.b2 = np.zeros(n_out, dtype=np.float32)
        # Input standardisation; fitted in fit().
        self.mean = np.zeros(n_in, dtype=np.float32)
        self.std = np.ones(n_in, dtype=np.float32)

    def standardize(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.std).astype(np.float32)

    def forward(self, features: np.ndarray, W1=None, W2=None) -> np.ndarray:
        """Return logits. Pass W1/W2 to evaluate with other weights (e.g. dequantised)."""
        W1 = self.W1 if W1 is None else W1
        W2 = self.W2 if W2 is None else W2
        x = self.standardize(features)
        h = np.maximum(x @ W1.T + self.b1, 0.0)
        return (h @ W2.T + self.b2).astype(np.float32)

    def fit(self, features: np.ndarray, labels: np.ndarray, *, epochs: int = 60,
            lr: float = 0.05, batch: int = 64, momentum: float = 0.9, seed: int = 0) -> list[float]:
        self.mean = features.mean(axis=0).astype(np.float32)
        self.std = np.maximum(features.std(axis=0), 1e-6).astype(np.float32)
        x_all = self.standardize(features)
        n_out = self.W2.shape[0]
        onehot = np.eye(n_out, dtype=np.float32)[labels]

        params = ["W1", "b1", "W2", "b2"]
        velocity = {p: np.zeros_like(getattr(self, p)) for p in params}
        rng = np.random.default_rng(seed)
        history: list[float] = []

        for _ in range(epochs):
            order = rng.permutation(len(labels))
            epoch_loss = 0.0
            for start in range(0, len(order), batch):
                idx = order[start:start + batch]
                x = x_all[idx]
                pre = x @ self.W1.T + self.b1
                h = np.maximum(pre, 0.0)
                probs = _softmax(h @ self.W2.T + self.b2)
                epoch_loss += float(-np.log(probs[np.arange(len(idx)), labels[idx]] + 1e-9).sum())

                d_logits = (probs - onehot[idx]) / len(idx)
                grads = {
                    "W2": d_logits.T @ h,
                    "b2": d_logits.sum(axis=0),
                }
                d_h = (d_logits @ self.W2) * (pre > 0)
                grads["W1"] = d_h.T @ x
                grads["b1"] = d_h.sum(axis=0)

                for p in params:
                    velocity[p] = momentum * velocity[p] - lr * grads[p].astype(np.float32)
                    setattr(self, p, (getattr(self, p) + velocity[p]).astype(np.float32))
            history.append(epoch_loss / len(labels))
        return history
