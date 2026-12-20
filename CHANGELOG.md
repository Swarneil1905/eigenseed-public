# Changelog

## 0.2.0

- Released D65-W in FP32 Safetensors with its matching fitted byte BPE tokenizer as a separate download.
- Added Story Studio with a local browser worker, streaming text, seed controls and cancellation.
- Documented weighted ending supervision, model limitations, artifact checksums and reproduction steps.
- Preserved the [Foundation evidence](FOUNDATION.md) and the original runtime.

## 0.1.0

First source-only release of Eigenseed Foundation 30M.

- CPU inference in Python and standalone C++17 with a shared format specification.
- Incremental attention, UTF-8 boundary repair and greedy or top-p decoding.
- Synthetic test vectors, cache parity checks and invalid-input tests.
- Model card and reproducibility notes.

Trained weights, learned merges and training data are excluded.
