import json
import struct

import numpy as np
import pytest

from emg_edge.augment import with_channel_dropout
from emg_edge.config import GESTURES, N_CH, N_CLASSES, UNKNOWN, WIN, ZC_THR
from emg_edge.export import (
    build_quantized,
    from_bytes,
    sha256_hex,
    to_bytes,
    verify_digest,
    write_model,
)
from emg_edge.features import window_features, windows_features
from emg_edge.mlp import MLP
from emg_edge.pipeline import run
from emg_edge.predict import Predictor
from emg_edge.quantize import dequantize, quantize_weights
from emg_edge.synth import make_windows


# ---- features -------------------------------------------------------------

def test_constant_window_features():
    x = np.full((WIN, N_CH), 0.5, dtype=np.float32)
    f = window_features(x).reshape(N_CH, 4)
    assert np.allclose(f[:, 0], 0.5)   # MAV
    assert np.allclose(f[:, 1], 0.5)   # RMS
    assert np.allclose(f[:, 2], 0.0)   # waveform length
    assert np.allclose(f[:, 3], 0.0)   # zero crossings


def test_alternating_window_counts_every_crossing():
    x = np.zeros((WIN, N_CH), dtype=np.float32)
    x[:, 0] = np.where(np.arange(WIN) % 2 == 0, 0.5, -0.5)
    f = window_features(x).reshape(N_CH, 4)
    assert f[0, 3] == pytest.approx((WIN - 1) / WIN)
    assert f[0, 2] == pytest.approx((WIN - 1) / WIN)


def test_small_steps_are_not_zero_crossings():
    x = np.zeros((WIN, N_CH), dtype=np.float32)
    step = float(ZC_THR) / 4  # sample-to-sample change is ZC_THR / 2, below threshold
    x[:, 0] = np.where(np.arange(WIN) % 2 == 0, step, -step)
    assert window_features(x).reshape(N_CH, 4)[0, 3] == 0.0


def test_feature_shape_is_checked():
    with pytest.raises(ValueError):
        window_features(np.zeros((WIN - 1, N_CH), dtype=np.float32))


# ---- synthetic data -------------------------------------------------------

def test_synthetic_windows_are_deterministic_and_balanced():
    x1, y1 = make_windows(10, seed=3)
    x2, y2 = make_windows(10, seed=3)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert x1.shape == (10 * N_CLASSES, WIN, N_CH)
    assert np.bincount(y1).tolist() == [10] * N_CLASSES
    assert set(GESTURES) and len(GESTURES) == N_CLASSES


# ---- network and quantisation --------------------------------------------

def test_training_learns_an_easy_problem():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, size=(3, 6)).astype(np.float32)
    labels = np.repeat(np.arange(3), 100)
    feats = (centres[labels] + rng.normal(0, 0.3, size=(300, 6))).astype(np.float32)
    mlp = MLP(6, 16, 3, seed=0)
    history = mlp.fit(feats, labels, epochs=30, seed=0)
    assert history[-1] < history[0]
    acc = (Predictor.from_mlp(mlp).logits(feats).argmax(axis=1) == labels).mean()
    assert acc > 0.95


def test_quantisation_error_is_bounded_by_half_a_step():
    w = np.random.default_rng(1).normal(0, 0.5, size=(8, 8)).astype(np.float32)
    q, scale = quantize_weights(w)
    assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
    assert np.max(np.abs(dequantize(q, scale) - w)) <= scale / 2 + 1e-7


def test_unknown_label_when_confidence_is_low():
    logits = np.zeros((1, 5), dtype=np.float32)  # uniform: top probability 0.2
    mlp = MLP(4, 4, 5, seed=0)
    pred = Predictor(mlp.W1, mlp.b1, mlp.W2, mlp.b2, mlp.mean, mlp.std, conf_thr=0.6)
    feats = np.zeros((1, 4), dtype=np.float32)
    # Force uniform logits by zeroing the output layer.
    pred.W2 = np.zeros_like(pred.W2)
    pred.b2 = np.zeros_like(pred.b2)
    labels, probs = pred.predict(feats)
    assert labels[0] == UNKNOWN
    assert np.allclose(probs, 0.2)


# ---- export format and digest ---------------------------------------------

def _small_model():
    rng = np.random.default_rng(0)
    n_in = N_CH * 4
    mlp = MLP(n_in, 8, N_CLASSES, seed=0)
    mlp.mean = rng.normal(size=n_in).astype(np.float32)
    mlp.std = np.abs(rng.normal(1.0, 0.1, size=n_in)).astype(np.float32) + 0.1
    q1, s1 = quantize_weights(mlp.W1)
    q2, s2 = quantize_weights(mlp.W2)
    return build_quantized(mlp.mean, mlp.std, q1, s1, mlp.b1, q2, s2, mlp.b2)


def test_model_round_trips_through_bytes():
    m = _small_model()
    back = from_bytes(to_bytes(m))
    assert back.n_ch == m.n_ch and back.win == m.win
    assert np.array_equal(back.q1, m.q1) and np.array_equal(back.q2, m.q2)
    assert np.array_equal(back.mean, m.mean) and np.array_equal(back.b2, m.b2)
    assert back.s1 == m.s1 and back.s2 == m.s2


def test_truncated_or_padded_model_is_rejected():
    data = to_bytes(_small_model())
    with pytest.raises(ValueError):
        from_bytes(data[:-1])
    with pytest.raises(ValueError):
        from_bytes(data + b"\x00")


def test_digest_detects_a_single_flipped_bit(tmp_path):
    m = _small_model()
    model_path, digest_path = write_model(tmp_path, m)
    data = model_path.read_bytes()
    assert verify_digest(data, digest_path.read_text())
    tampered = bytearray(data)
    tampered[100] ^= 0x01
    assert not verify_digest(bytes(tampered), digest_path.read_text())


@pytest.mark.parametrize(
    "offset, value, what",
    [
        (8, struct.pack("<I", 200), "channel count"),
        (16, struct.pack("<I", 0), "hidden size"),
        (28, struct.pack("<f", 1.5), "confidence threshold"),
        (24, struct.pack("<f", float("nan")), "zero-crossing threshold"),
        (32, struct.pack("<f", float("nan")), "mean"),
    ],
)
def test_out_of_range_or_non_finite_model_is_rejected(offset, value, what):
    data = bytearray(to_bytes(_small_model()))
    data[offset:offset + len(value)] = value
    with pytest.raises(ValueError):
        from_bytes(bytes(data))


@pytest.mark.parametrize("text", ["", "   \n", "abc  model.bin", "g" * 64 + "  model.bin"])
def test_malformed_digest_text_is_rejected_not_crashing(text):
    assert not verify_digest(b"anything", text)


def test_upper_case_digest_is_accepted():
    data = to_bytes(_small_model())
    assert verify_digest(data, sha256_hex(data).upper() + "  model.bin\n")


def test_non_finite_input_gives_unknown_with_zero_probability():
    predictor = Predictor.from_quantized(_small_model())
    features = np.zeros((3, N_CH * 4), dtype=np.float32)
    features[0, 0] = np.nan
    features[1, 5] = np.inf
    labels, probs = predictor.predict(features)
    assert labels[0] == UNKNOWN and labels[1] == UNKNOWN
    assert probs[0].sum() == 0.0 and probs[1].sum() == 0.0
    assert np.isclose(probs[2].sum(), 1.0)


def test_channel_dropout_zeroes_exactly_one_channel_per_copy():
    windows, labels = make_windows(4, seed=0)
    x, y = with_channel_dropout(windows, labels, copies=2, seed=1)
    n = len(windows)
    assert x.shape == (3 * n, WIN, N_CH) and np.array_equal(y, np.tile(labels, 3))
    assert np.array_equal(x[:n], windows)
    dead = (np.abs(x[n:]).sum(axis=1) == 0.0)
    assert (dead.sum(axis=1) == 1).all()


def test_channel_dropout_rejects_negative_copies():
    windows, labels = make_windows(2, seed=0)
    with pytest.raises(ValueError):
        with_channel_dropout(windows, labels, copies=-1, seed=0)


# ---- end to end -----------------------------------------------------------

def test_quick_pipeline_writes_all_artifacts(tmp_path):
    metrics = run(tmp_path, n_train=40, n_test=20, seed=0, epochs=10)
    for name in ["model.bin", "model.sha256", "metrics.json", "report.md",
                 "golden/windows.txt", "golden/expected.txt"]:
        assert (tmp_path / name).exists(), name
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["accuracy_float32"] == metrics["accuracy_float32"]
    golden_lines = (tmp_path / "golden" / "expected.txt").read_text().strip().splitlines()
    assert len(golden_lines) == 16
    assert verify_digest((tmp_path / "model.bin").read_bytes(),
                         (tmp_path / "model.sha256").read_text())
