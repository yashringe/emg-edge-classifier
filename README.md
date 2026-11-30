# emg-edge-classifier

A gesture classifier for surface EMG (sEMG) that is trained in Python, quantised to int8 weights, and run by a small C runtime. The C runtime refuses to load a model whose SHA-256 digest does not match. CI runs the whole chain without hardware.

## Status

- **Data:** synthetic sEMG windows. The generator is in `src/emg_edge/synth.py`. It is there so the pipeline can run in CI. Results from synthetic data show that the code works. They do not show how the model performs on people.
- **Verified in CI:** Python unit tests, the training and export pipeline with accuracy gates, the C build with `-Werror`, C unit tests, and the same tests under AddressSanitizer and UBSan. A Python-to-C golden test checks that both sides give the same labels and logits.
- **Not yet done:** running on a Raspberry Pi, measuring latency and energy per inference, and testing with real EMG recordings. These need the hardware and are listed under next steps.

## Results (synthetic data, seed 0)

From `build/pipeline/metrics.json` in the CI run:

| Metric | Value |
|---|---|
| Accuracy, float32 | 0.989 |
| Accuracy, int8 weights | 0.989 |
| Quantisation drop | 0.000 |
| Coverage at confidence 0.6 | 0.997 |
| Accuracy on accepted windows | 0.991 |
| Noise sigma 0.10 | 0.863 |
| Channel dropout, worst channel | 0.361 |
| Model size | 1628 bytes |

The channel-dropout result is the important one. With one channel dead, accuracy can fall to about 36% on synthetic data. A real device will lose electrodes, so the next step is training with channel dropout (see next steps).

## How it works

```
synthetic or real windows (200 samples x 8 channels)
  -> features per channel: MAV, RMS, waveform length, zero crossings
  -> MLP 32 -> 32 -> 5 (ReLU, softmax), trained in NumPy
  -> int8 weights, float32 activations (weight-only quantisation)
  -> model.bin + model.sha256
  -> C runtime: verify digest, parse, extract features, classify
```

A window is labelled `unknown` when the top probability is below 0.6. For a prosthetic, holding still is safer than acting on a guess.

## Model file and integrity

The binary format is documented at the top of `src/emg_edge/export.py`. The C runtime checks the header against its own constants (window length, channel count and the range of each size) and checks that the file length is exactly right.

`model.sha256` holds the SHA-256 of `model.bin`. The runtime computes the digest and refuses to load on a mismatch (exit status 3).

**What this does not do:** a digest shows that the file has not changed since the digest was written. It does not show who wrote it. If someone can replace both files, the check passes. A signature (for example Ed25519, with the public key compiled into the device) would fix that. It is not implemented yet.

## Run it

```bash
# Python: tests and pipeline
pip install -e ".[dev]"
pytest -q
python scripts/run_pipeline.py --out build/pipeline   # exits 1 if the accuracy gates fail

# C: build, test, run
make -C edge test PIPE=../build/pipeline
make -C edge clean && make -C edge SAN=1 test PIPE=../build/pipeline   # with AddressSanitizer and UBSan
edge/build/emg_infer -m build/pipeline/model.bin -d build/pipeline/model.sha256 -i build/pipeline/golden/windows.txt
```

`emg_infer` reads one sample per line (8 floats), groups 200 lines into a window, and prints `window N label L prob P`.

## Repository layout

```
src/emg_edge/     Python: synthetic data, features, MLP, quantisation, export, pipeline
scripts/          run_pipeline.py entry point
tests/            pytest tests (features, training, quantisation, format, end to end)
edge/include/     C headers (model, SHA-256)
edge/src/         C runtime and CLI
edge/tests/       C tests, including golden comparison with Python
.github/workflows CI: python job, then C job using the pipeline's output
```

## Limitations

- Synthetic data only. Accuracy on real sEMG will be lower and needs measuring on recordings from people.
- Weight-only quantisation: weights are int8, but activations and arithmetic are float32. The memory saving is real. The speed and energy gains are not measured yet.
- Feature definitions are fixed in code. They are not tuned for a particular electrode setup.
- The digest check protects integrity, not authenticity (see above).

## Next steps

1. Add a loader for real recordings (for example the public NinaPro sEMG datasets, or lab data), with subject-wise train and test splits.
2. Train with channel dropout and noise augmentation, and check the robustness numbers again.
3. Build the C runtime for the Raspberry Pi and measure latency per window and energy per inference with a USB power meter. Record results in `docs/`.
4. Add signed models (Ed25519) and a key-rotation note.
5. Compare int8 weights with full int8 inference (quantised activations) on the device.
