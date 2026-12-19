# Changelog

## 0.2.0 (2026-12-19)

### Fixed
- C runtime and Python predictor return `unknown` with probability 0 for windows with NaN, infinity or overflowing values. Before, the C runtime turned NaN into 0 in the ReLU and answered from the biases; Python labelled NaN as gesture 0 (rest).
- `emg_infer` stops with status 1 on too few or too many values, non-finite numbers and over-long lines instead of silently ignoring or mis-splitting them.
- Models with a non-finite mean are refused. The Python loader now applies the same header, size and finiteness checks as the C runtime.
- Digest must be 64 hex characters; comparisons no longer stop at the first difference (C) and use `hmac.compare_digest` (Python). An empty digest file no longer raises.
- `model.bin` and `model.sha256` are each written atomically.

### Added
- Training with channel dropout (`src/emg_edge/augment.py`, `--dropout-copies`). Worst single dead channel: 0.361 -> 0.946 accuracy on synthetic data.
- Pipeline gate: accuracy with the worst dead channel must be at least 0.85.
- CI: job timeouts, cancelled duplicate runs, no persisted checkout credentials.

## 0.1.0

- Initial version: synthetic sEMG data, NumPy MLP, int8 weights, binary model format, C runtime with SHA-256 check, golden test, sanitizer builds.
