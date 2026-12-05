# Changelog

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
