# Changelog

## 0.3.0

- **`rms_wl32` 32-channel encoder upgrade**: Default `preprocess`, `load_pretrained` (`load_pretrained_encoder`), and `personalize` now use the confirmed 32-channel `rms_wl32` representation (16 RMS bins + 16 Waveform Length bins, each globally RMS-normalized + `log1p`, seed-2101 standard CE source encoder, `9,504` encoder params / `10,544` total with head). Legacy v0.1.0/v0.2.0 16-channel (`rms16`) personalized `.npz` archives remain 100% loadable and predictable via automatic channel inference (`conv1.weight.shape[1]`) and `feature_set="rms16"` support.
- **CPU personalization acceleration**: Accelerated `personalize()` with pre-staged contiguous calibration tensors, pre-generated seeded batch indices, `foreach=True` Adam, fused `L_inf` finiteness checks, and opt-in `num_threads` (default `1` preserves single-thread determinism).
- **Zero-PyTorch pure-NumPy runtime (`myoe.numpy_runtime`)**: Added standalone `NumPyMyoEModel`, `load_numpy_model`, `preprocess_window_numpy`, and `preprocess_recording_numpy` supporting both `rms_wl32` (32-ch) and legacy `rms16` (16-ch) archives with PEP 562 lazy `torch` imports.
- **Arbitrary-chunk ring-buffer streaming (`myoe.StreamingSession`)**: Added software chunk-based streaming with exact `Fraction`-based 200 ms / 100 ms windowing, automatic `rms_wl32`/`rms16` dispatch, and strict chunk-size invariance (software streaming only; not connected to live hardware).
- **SupCon pretraining note (clean negative result)**: Cross-subject Supervised Contrastive (SupCon) pretraining on `rms_wl32` did not improve over standard cross-entropy pretraining and was not adopted.

## 0.2.0

- **Optional Fast personalization mode (`mode="fast"`)**: Runs 1,000 updates on the same 2,000-step warmup-plus-cosine schedule (`truncated_from_2000_cosine`) before refitting the calibration-only head, keeping `mode="standard"` (2,000 updates) as the bit-for-bit v0.1.0 default. Persists `personalization_mode` and schedule metadata in saved `.npz` archives while remaining 100% backward-compatible with v0.1.0 archives.
- **Classifier head retention (clean negative result)**: Retained the original L2-regularized logistic regression head (`logreg_rho1e-3`) after exploratory Session 1 head comparisons showed no reliable gain warranting replacement.
- **Causal temporal prediction (`myoe.ContinuousPredictor`, `myoe.TemporalConfig`)**: Stateful, strictly causal logit EMA smoothing (`smoothing_alpha=0.5`), confidence abstention (`min_confidence=0.45` on `max_prob`), optional dwell filtering (`min_dwell=1` or `2`), and explicit `.reset()` for trial/session boundaries.
- **Diagnostic signal & calibration quality checks (`myoe.assess_recording_quality`, `myoe.assess_calibration_quality`)**: Strictly advisory per-channel physical-mV checks (non-finite, dropout/dead channel, relative RMS anomalies, flatline, rail clipping, elevated DC offset) plus calibration class coverage/balance and optional adapted-embedding cosine separability margin. Does not drop channels, impute samples, or alter model predictions.
- **Streamlit demo & benchmarks**: Added Personalization Mode selector, causal temporal playback controls (EMA, abstention, dwell, coverage/jitter/confidence traces), collapsible Signal & Calibration Quality Diagnostics panel, and extended `benchmarks/latency.py` with causal step and quality check timings.

## 0.1.0

- Standalone CPU-oriented source encoder, preprocessing, personalization and recorded-signal inference.
- Recorded-signal demonstration and personalized checkpoint import/export.
- Tests, benchmark tooling, provenance and reproducibility documentation.
