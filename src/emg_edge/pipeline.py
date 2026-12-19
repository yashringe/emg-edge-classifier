"""End-to-end pipeline: synthetic data -> features -> train -> int8 -> export -> checks.

Writes into the output directory:
  model.bin, model.sha256        the artifact the C runtime loads
  golden/windows.txt             raw samples for a few test windows (text)
  golden/expected.txt            label, probability and logits the runtime must match
  metrics.json, report.md        accuracy, quantisation drop, robustness

The run fails (non-zero exit) if the float model is too weak, quantisation
costs too much accuracy, or one dead channel breaks the model, so a green CI
run means the model is usable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .augment import with_channel_dropout
from .config import GESTURES, N_CH, N_CLASSES, N_HIDDEN, UNKNOWN, WIN
from .export import build_quantized, write_model
from .features import windows_features
from .mlp import MLP
from .predict import Predictor
from .quantize import quantize_weights
from .synth import make_windows

MIN_FLOAT_ACCURACY = 0.90
MAX_QUANT_DROP = 0.02
MIN_DROPOUT_ACCURACY = 0.85   # worst single dead channel
DROPOUT_COPIES = 1
NOISE_SIGMAS = (0.02, 0.05, 0.10)
GOLDEN_WINDOWS = 16


def _accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float((pred == y).mean())


def run(out_dir: Path, *, n_train: int = 400, n_test: int = 200, seed: int = 0,
        epochs: int = 60, dropout_copies: int = DROPOUT_COPIES) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = make_windows(n_train, seed)
    x_test, y_test = make_windows(n_test, seed + 1)
    x_fit, y_fit = with_channel_dropout(x_train, y_train, dropout_copies, seed + 3)
    f_train = windows_features(x_fit)
    f_test = windows_features(x_test)

    mlp = MLP(f_train.shape[1], N_HIDDEN, N_CLASSES, seed=seed)
    loss = mlp.fit(f_train, y_fit, epochs=epochs, seed=seed)

    float_pred = Predictor.from_mlp(mlp).logits(f_test).argmax(axis=1)
    acc_float = _accuracy(float_pred, y_test)

    q1, s1 = quantize_weights(mlp.W1)
    q2, s2 = quantize_weights(mlp.W2)
    qm = build_quantized(mlp.mean, mlp.std, q1, s1, mlp.b1, q2, s2, mlp.b2)
    int8 = Predictor.from_quantized(qm)

    int8_pred = int8.logits(f_test).argmax(axis=1)
    acc_int8 = _accuracy(int8_pred, y_test)
    labels, _ = int8.predict(f_test)
    accepted = labels != UNKNOWN
    coverage = float(accepted.mean())
    acc_accepted = _accuracy(labels[accepted], y_test[accepted]) if accepted.any() else 0.0

    robustness = {}
    rng = np.random.default_rng(seed + 2)
    for sigma in NOISE_SIGMAS:
        noisy = x_test + rng.normal(0.0, sigma, size=x_test.shape).astype(np.float32)
        robustness[f"noise_sigma_{sigma:.2f}"] = _accuracy(
            int8.logits(windows_features(noisy)).argmax(axis=1), y_test)
    dropout = []
    for ch in range(N_CH):
        dropped = x_test.copy()
        dropped[:, :, ch] = 0.0
        dropout.append(_accuracy(int8.logits(windows_features(dropped)).argmax(axis=1), y_test))
    robustness["channel_dropout_min"] = min(dropout)
    robustness["channel_dropout_mean"] = float(np.mean(dropout))

    model_path, digest_path = write_model(out_dir, qm)
    _write_golden(out_dir / "golden", x_test[:GOLDEN_WINDOWS], int8)

    metrics = {
        "seed": seed,
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "epochs": epochs,
        "channel_dropout_copies": dropout_copies,
        "final_train_loss": round(loss[-1], 6),
        "accuracy_float32": round(acc_float, 4),
        "accuracy_int8_weights": round(acc_int8, 4),
        "quantisation_drop": round(acc_float - acc_int8, 4),
        "confidence_threshold": round(float(int8.conf_thr), 3),
        "coverage": round(coverage, 4),
        "accuracy_on_accepted": round(acc_accepted, 4),
        "robustness": {k: round(v, 4) for k, v in robustness.items()},
        "model_bytes": model_path.stat().st_size,
        "gates": {
            "min_float_accuracy": MIN_FLOAT_ACCURACY,
            "max_quantisation_drop": MAX_QUANT_DROP,
            "min_channel_dropout_accuracy": MIN_DROPOUT_ACCURACY,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(_report(metrics), encoding="utf-8")
    return metrics


def _write_golden(golden_dir: Path, windows: np.ndarray, predictor: Predictor) -> None:
    golden_dir.mkdir(parents=True, exist_ok=True)
    samples = windows.reshape(-1, N_CH)
    windows_txt = golden_dir / "windows.txt"
    np.savetxt(windows_txt, samples, fmt="%.9g")
    # Re-read the text so the expectations use exactly the values C will read.
    reread = np.loadtxt(windows_txt, dtype=np.float32).reshape(len(windows), WIN, N_CH)
    if not np.array_equal(reread, windows):
        raise RuntimeError("golden text does not round-trip to the same float32 values")
    labels, probs = predictor.predict(windows_features(reread))
    logits = predictor.logits(windows_features(reread))
    lines = []
    for lab, prob, lg in zip(labels, probs.max(axis=1), logits):
        values = " ".join(f"{v:.9g}" for v in lg)
        lines.append(f"{int(lab)} {float(prob):.9g} {values}")
    (golden_dir / "expected.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def _report(m: dict) -> str:
    rob = m["robustness"]
    rows = "\n".join(
        f"| {k.replace('_', ' ')} | {v:.4f} |" for k, v in rob.items()
    )
    return f"""# Pipeline report (synthetic data)

**Data:** synthetic sEMG windows, not recordings from people. Results show that the
pipeline works end to end; they do not show clinical performance.

| Metric | Value |
|---|---|
| Gestures | {", ".join(GESTURES)} |
| Train / test windows | {m["train_windows"]} / {m["test_windows"]} |
| Channel-dropout copies in training | {m["channel_dropout_copies"]} |
| Accuracy, float32 | {m["accuracy_float32"]:.4f} |
| Accuracy, int8 weights | {m["accuracy_int8_weights"]:.4f} |
| Quantisation drop | {m["quantisation_drop"]:.4f} |
| Coverage at threshold {m["confidence_threshold"]} | {m["coverage"]:.4f} |
| Accuracy on accepted windows | {m["accuracy_on_accepted"]:.4f} |
| Model size (bytes) | {m["model_bytes"]} |

## Robustness (int8 model)

| Perturbation | Accuracy |
|---|---|
{rows}

Not measured here: latency and energy per inference on the Raspberry Pi. Those
need the hardware and are listed as next steps in the README.
"""


def _check_gates(m: dict) -> list[str]:
    problems = []
    if m["accuracy_float32"] < MIN_FLOAT_ACCURACY:
        problems.append(
            f"float32 accuracy {m['accuracy_float32']:.4f} below {MIN_FLOAT_ACCURACY}")
    if m["quantisation_drop"] > MAX_QUANT_DROP:
        problems.append(
            f"quantisation drop {m['quantisation_drop']:.4f} above {MAX_QUANT_DROP}")
    worst = m["robustness"]["channel_dropout_min"]
    if worst < MIN_DROPOUT_ACCURACY:
        problems.append(
            f"accuracy with the worst dead channel {worst:.4f} below {MIN_DROPOUT_ACCURACY}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("build/pipeline"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="small run for smoke tests")
    parser.add_argument("--dropout-copies", type=int, default=DROPOUT_COPIES,
                        help="training copies with one dead channel (0 = no augmentation)")
    args = parser.parse_args(argv)

    if args.quick:
        metrics = run(args.out, n_train=60, n_test=30, seed=args.seed, epochs=15,
                      dropout_copies=args.dropout_copies)
    else:
        metrics = run(args.out, seed=args.seed, dropout_copies=args.dropout_copies)

    print(json.dumps(metrics, indent=2))
    problems = _check_gates(metrics)
    if problems and not args.quick:
        for p in problems:
            print(f"GATE FAILED: {p}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
