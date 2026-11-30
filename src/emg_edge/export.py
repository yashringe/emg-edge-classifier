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


def from_bytes(data: bytes) -> QuantizedModel:
    magic, version, n_ch, win, n_hidden, n_out, zc_thr, conf_thr = _HEADER.unpack_from(data, 0)
    if magic != MODEL_MAGIC or version != MODEL_VERSION:
        raise ValueError("not an EMG1 model file")
    n_in = n_ch * FEATS_PER_CH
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
    if pos != len(data):
        raise ValueError("unexpected trailing bytes in model file")
    return QuantizedModel(n_ch, win, float(zc_thr), float(conf_thr), mean, std,
                          np.float32(s1), q1, b1, np.float32(s2), q2, b2)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_line(data: bytes, name: str = "model.bin") -> str:
    return f"{sha256_hex(data)}  {name}\n"


def verify_digest(data: bytes, digest_text: str) -> bool:
    expected = digest_text.strip().split()[0].lower()
    return len(expected) == 64 and sha256_hex(data) == expected


def write_model(out_dir: Path, m: QuantizedModel) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = to_bytes(m)
    model_path = out_dir / "model.bin"
    digest_path = out_dir / "model.sha256"
    model_path.write_bytes(data)
    digest_path.write_text(digest_line(data), encoding="ascii")
    return model_path, digest_path
