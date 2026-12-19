"""Binary model format shared with the C runtime, plus SHA-256 digests.

Layout (all little-endian):

  offset  size  field
  0       4     magic "EMG1"
  4       4     version (u32) = 1
  8       4     n_ch (u32)
  12      4     win (u32)
  16      4     n_hidden (u32)
  20      4     n_out (u32)
  24      4     zc_thr (f32)
  28      4     conf_thr (f32)
  32      4*F   mean (f32), F = n_ch * 4
  ...     4*F   std (f32)
  ...     4     scale1 (f32)
  ...     H*F   W1 int8, row-major [hidden][feature]
  ...     4*H   b1 (f32)
  ...     4     scale2 (f32)
  ...     O*H   W2 int8, row-major [output][hidden]
  ...     4*O   b2 (f32)

The digest file holds the SHA-256 of model.bin in the standard
"<hex>  model.bin" form. The runtime refuses to load a model whose digest
does not match. This detects corruption and tampering with the file alone; it
does not prove who produced the model (that needs a signature, see README).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CONF_THR, FEATS_PER_CH, MODEL_MAGIC, MODEL_VERSION, N_CH, WIN, ZC_THR

_HEADER = struct.Struct("<4sIIIIIff")


@dataclass
class QuantizedModel:
    n_ch: int
    win: int
    zc_thr: float
    conf_thr: float
    mean: np.ndarray
    std: np.ndarray
    s1: np.float32
    q1: np.ndarray   # int8 [n_hidden, n_in]
    b1: np.ndarray   # float32 [n_hidden]
    s2: np.float32
    q2: np.ndarray   # int8 [n_out, n_hidden]
    b2: np.ndarray   # float32 [n_out]

    @property
    def n_in(self) -> int:
        return self.q1.shape[1]

    @property
    def n_hidden(self) -> int:
        return self.q1.shape[0]

    @property
    def n_out(self) -> int:
        return self.q2.shape[0]


def build_quantized(mean, std, q1, s1, b1, q2, s2, b2) -> QuantizedModel:
    return QuantizedModel(
        n_ch=N_CH, win=WIN, zc_thr=float(ZC_THR), conf_thr=float(CONF_THR),
        mean=np.asarray(mean, np.float32), std=np.asarray(std, np.float32),
        s1=np.float32(s1), q1=np.asarray(q1, np.int8), b1=np.asarray(b1, np.float32),
        s2=np.float32(s2), q2=np.asarray(q2, np.int8), b2=np.asarray(b2, np.float32),
    )


def to_bytes(m: QuantizedModel) -> bytes:
    assert m.n_in == m.n_ch * FEATS_PER_CH
    parts = [
        _HEADER.pack(MODEL_MAGIC, MODEL_VERSION, m.n_ch, m.win, m.n_hidden, m.n_out,
                     m.zc_thr, m.conf_thr),
        m.mean.astype("<f4").tobytes(),
        m.std.astype("<f4").tobytes(),
        struct.pack("<f", float(m.s1)),
        m.q1.astype(np.int8).tobytes(),
        m.b1.astype("<f4").tobytes(),
        struct.pack("<f", float(m.s2)),
        m.q2.astype(np.int8).tobytes(),
        m.b2.astype("<f4").tobytes(),
    ]
    return b"".join(parts)


MAX_HIDDEN = 64   # same limits as edge/include/emg_model.h
MAX_OUT = 8


def from_bytes(data: bytes) -> QuantizedModel:
    """Parse a model file with the same checks as the C runtime.

    Raises ValueError for a wrong magic or version, sizes out of range, a file
    of the wrong length, or non-finite values.
    """
    if len(data) < _HEADER.size:
        raise ValueError("model file shorter than its header")
    magic, version, n_ch, win, n_hidden, n_out, zc_thr, conf_thr = _HEADER.unpack_from(data, 0)
    if magic != MODEL_MAGIC or version != MODEL_VERSION:
        raise ValueError("not an EMG1 model file")
    if win != WIN or not 1 <= n_ch <= N_CH:
        raise ValueError(f"window {win} or channel count {n_ch} does not match this build")
    if not 1 <= n_hidden <= MAX_HIDDEN or not 2 <= n_out <= MAX_OUT:
        raise ValueError(f"layer sizes out of range: hidden {n_hidden}, out {n_out}")
    if not (np.isfinite(zc_thr) and zc_thr >= 0.0):
        raise ValueError("zero-crossing threshold must be finite and not negative")
    if not (np.isfinite(conf_thr) and 0.0 <= conf_thr <= 1.0):
        raise ValueError("confidence threshold must be between 0 and 1")

    n_in = n_ch * FEATS_PER_CH
    expected = (_HEADER.size + 8 * n_in + 4 + n_hidden * n_in + 4 * n_hidden
                + 4 + n_out * n_hidden + 4 * n_out)
    if len(data) != expected:
        raise ValueError(f"model file has {len(data)} bytes, expected {expected}")
    pos = _HEADER.size

    def take_f32(count: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=pos).astype(np.float32)
        pos += 4 * count
        return arr

    def take_i8(count: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(data, dtype=np.int8, count=count, offset=pos).copy()
        pos += count
        return arr

    mean = take_f32(n_in)
    std = take_f32(n_in)
    s1 = take_f32(1)[0]
    q1 = take_i8(n_hidden * n_in).reshape(n_hidden, n_in)
    b1 = take_f32(n_hidden)
    s2 = take_f32(1)[0]
    q2 = take_i8(n_out * n_hidden).reshape(n_out, n_hidden)
    b2 = take_f32(n_out)

    for name, arr in (("mean", mean), ("b1", b1), ("b2", b2)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
    for name, arr in (("std", std), ("scale1", np.array([s1])), ("scale2", np.array([s2]))):
        if not (np.isfinite(arr).all() and (arr > 0).all()):
            raise ValueError(f"{name} must be finite and positive")
    return QuantizedModel(n_ch, win, float(zc_thr), float(conf_thr), mean, std,
                          np.float32(s1), q1, b1, np.float32(s2), q2, b2)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_line(data: bytes, name: str = "model.bin") -> str:
    return f"{sha256_hex(data)}  {name}\n"


def verify_digest(data: bytes, digest_text: str) -> bool:
    """True if digest_text starts with the SHA-256 of data (64 hex characters)."""
    fields = digest_text.split()
    if not fields:
        return False
    expected = fields[0].lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        return False
    return hmac.compare_digest(sha256_hex(data), expected)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_model(out_dir: Path, m: QuantizedModel) -> tuple[Path, Path]:
    """Write model.bin and model.sha256. Each file is replaced in one step, so a
    crash cannot leave a half-written model next to a valid digest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = to_bytes(m)
    model_path = out_dir / "model.bin"
    digest_path = out_dir / "model.sha256"
    _write_atomic(model_path, data)
    _write_atomic(digest_path, digest_line(data).encode("ascii"))
    return model_path, digest_path
