"""Shared constants. The C runtime in edge/ uses the same values; the model
header stores them so a mismatch is detected when the model is loaded."""

import numpy as np

N_CH = 8                     # sEMG channels
WIN = 200                    # samples per window (e.g. 200 ms at 1 kHz)
FEATS_PER_CH = 4             # MAV, RMS, waveform length, zero crossings
N_FEAT = N_CH * FEATS_PER_CH
ZC_THR = np.float32(0.01)    # minimum step for a zero crossing to count
CONF_THR = np.float32(0.6)   # below this top probability the output is "unknown"

GESTURES = ("rest", "fist", "open", "pinch", "wrist_flex")
N_CLASSES = len(GESTURES)
UNKNOWN = -1

MODEL_MAGIC = b"EMG1"
MODEL_VERSION = 1
N_HIDDEN = 32
