# Technical details

MyoE expects 16 forearm channels ordered F1 through F16, sampled at 2048 Hz and expressed in physical millivolts. A five-second recording is cropped to the fixed 0.5–4.5 s interval, then divided into 200 ms windows at 100 ms strides, yielding 39 windows. Twenty contiguous ten-millisecond bins form the temporal axis. In `v0.3.0`, the default `rms_wl32` feature set computes 16 per-bin RMS channels (`sqrt(mean(x^2))`) and 16 per-bin Waveform Length channels (`mean(|x[t+1] - x[t]|)`), normalizes each 16×20 block independently by its window global RMS (`q_rms`, `q_wl`), applies `log1p`, and concatenates `[RMS_16, WL_16]` into a `(32, 20)` `float32` tensor (zero blocks map to zero). The legacy `rms16` representation (`(16, 20)`) remains available via `feature_set="rms16"`. Preprocessing is strictly per window and does not fit population normalization statistics.

The default `v0.3.0` source encoder (`rms_wl32`, 9,504 encoder parameters; 10,544 including the affine head) uses two Conv1d layers with kernel 3 and padding 1, GroupNorm with 8 groups and epsilon 1e-5, and ReLU, with channel widths 32→32→64 (legacy `rms16` uses 16→32→64, 7,968 / 9,008 parameters). Temporal mean and zero-safe L2 normalization produce 64-dimensional features. Standard cross-entropy source pretraining is retained (an exploratory Cross-Subject SupCon pretraining study on `rms_wl32` yielded a clean negative result and was not adopted). The affine head maps the 64-D features to 16 gesture classes.

Target adaptation uses the source initialization, deterministic sampling, Adam, and a 2,000-step warmup-plus-cosine learning-rate schedule (`warmup=100`, `peak_lr=0.001`, `min_lr=0.00001`). `personalize` supports `mode="standard"` (default, 2,000 updates) and `mode="fast"` (1,000 updates truncated from the same 2,000-step cosine curve). Both modes discard the temporary training head and independently fit a final calibration-only head on the real calibration windows. Class IDs are 1 through 16. See the [model card](model-card.md) for provenance and study results.

`preprocess` accepts an array of shape `(10240, 16)` and returns 39 windows of shape `(32, 20)` for `feature_set="rms_wl32"` (or `(16, 20)` for `feature_set="rms16"`). `predict_windows` operates on processed windows; `predict_recording` automatically dispatches `model.feature_set`. The source checkpoint has no head, so `fit_head` or `personalize` must be called before prediction. Personalization expects 39 chronological windows for each of 16 gesture classes from one repetition per gesture. Use package functions to save and load personalized models as validated NPZ arrays. Personalized archives persist `personalization_mode`, `feature_set`, `encoder_in_channels`, and schedule metadata (`adaptation_steps`, `warmup_steps`, `schedule_total_steps`, `schedule_type`, `peak_lr`, `min_lr`) in a schema-validated `metadata.json` entry; legacy v0.1.0/v0.2.0 16-channel archives without `feature_set` remain fully supported by inferring `feature_set="rms16"` and `encoder_in_channels=16` from `layers.0.weight.shape[1]` (failing closed on any shape/metadata mismatch). Load files only from trusted sources.

The source recordings used a specific electrode montage from healthy adult volunteers. Signal units, hardware, electrode placement and preprocessing must match or be separately validated before interpreting predictions.

## Causal temporal prediction (`myoe.temporal`)

`ContinuousPredictor` wraps a personalized `MyoEModel` for strictly causal, window-by-window inference with explicit `.reset()` at trial or session boundaries:

- **Causal logit EMA**: `smoothed_t = alpha * logits_t + (1 - alpha) * smoothed_{t-1}` (default `smoothing_alpha=0.5`; `None` or `1.0` disables smoothing).
- **Confidence abstention**: abstains (`predicted_label=None`, `abstained=True`) when `max(softmax(smoothed_t)) < min_confidence` (default `0.45`; `None` or `0.0` disables abstention).
- **Dwell filtering**: optional `min_dwell` (default `1`; set `2` for extra transition stability) requires `min_dwell` consecutive identical argmax windows before switching the committed gesture label.

`predict_windows` and `predict_recording` remain stateless and bit-for-bit identical to v0.1.0.

## Diagnostic quality checks (`myoe.quality`)

`assess_recording_quality` and `assess_calibration_quality` are strictly advisory and never drop channels, impute samples, or alter model inputs/outputs. Per-channel metrics are evaluated on the cropped `[0.5, 4.5)` s physical-mV segment using GRABMyo Session 1 calibrated defaults:

- **Errors** (`status="error"`): non-finite samples (`NaN`/`Inf`), dropout/dead channel (`RMS < 0.002 mV`), severe low amplitude (`rel_rms < 0.10`), severe spike/high-impedance anomaly (`rel_rms > 6.0`), and flatlined/detached electrode (`flatline_frac > 0.25` with `|dx| <= 1e-6 mV`).
- **Warnings** (`status="warning"`): rail clipping/saturation (`clip_plateau_frac > 0.05` within `1e-4` relative of repeated rail extremes) and elevated DC offset (`|mean|/RMS > 0.05`).
- **Calibration checks**: checks all recordings, gesture coverage/class balance, and (when a `MyoEModel` is supplied) advisory adapted-embedding mean cosine separability margin (`< 0.20` for 1-shot; `< 0.12` for multi-shot).

## Zero-PyTorch pure-NumPy runtime (`myoe.numpy_runtime`) & chunk streaming (`myoe.streaming`)

- `load_numpy_model` loads any schema-validated v0.1.0, v0.2.0, or v0.3.0 `.npz` archive into a `NumPyMyoEModel` using only the Python standard library and NumPy (zero PyTorch imports). It reproduces the exact `Encoder` forward pass (`Conv1d(32→32→64, k=3, p=1)` for `rms_wl32` and `16→32→64` for legacy `rms16`, `GroupNorm(8, eps=1e-5)`, `ReLU`, temporal mean, zero-safe L2 norm) and `float64` affine head within `<= 1e-5` of PyTorch.
- `StreamingSession` wraps a `NumPyMyoEModel` (default backend) or `MyoEModel` with `ContinuousPredictor` and a bounded 2,048-sample ring buffer. `.push_samples(chunk)` accepts arbitrary `(16, n_samples)` chunks, extracts exact `Fraction`-timed 200 ms windows every 100 ms hop matching `preprocess`, and emits chunk-size-invariant `StepPrediction` outputs. `.reset()` clears both ring-buffer and temporal state. `StreamingSession` is a software streaming pipeline and is not connected to physical sEMG hardware.
- `personalize` accepts an optional `num_threads: int = 1` argument (default `1` preserves single-thread deterministic execution; opt-in `num_threads > 1` can speed up CPU adaptation, though multi-threaded float32 reductions are not guaranteed bit-identical across hardware/BLAS backends).
