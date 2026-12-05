# MyoE

**Lightweight cross-user sEMG gesture recognition and personalization.** MyoE adapts a source-pretrained convolutional encoder to a user's labeled calibration recordings and reconstructs a 16-gesture classifier. It runs on CPU and takes 16 forearm channels.

This research prototype operates on recorded sEMG. It has not been clinically validated and does not control a prosthesis or connect to live hardware.

![MyoE recorded-signal demo using synthetic data](docs/demo-screenshot.png)

## Architecture

```mermaid
flowchart LR
  A[16 channels × 20 RMS bins] --> B[Conv1d 16→32 · GroupNorm · ReLU]
  B --> C[Conv1d 32→64 · GroupNorm · ReLU]
  C --> D[Temporal mean · L2 normalization]
  D --> E[64-dimensional embedding]
  E --> F[Calibration-only 16-class linear head]
```

The source encoder contains 7,968 parameters. A personalized model contains 9,008 including its affine head. Standard personalization (`mode="standard"`, default, bit-for-bit identical to v0.1.0) performs 2,000 updates on labeled calibration examples, then refits the final head using only calibration examples. Optional Fast personalization (`mode="fast"`) runs 1,000 updates on the same 2,000-step warmup-plus-cosine schedule before refitting the head. The source checkpoint requires a fitted head before prediction.

## Install and run

Create a Python 3.11–3.14 virtual environment, install the project, and start the recorded-signal demo.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[demo,test]'
streamlit run demo/app.py
```

On Linux, activate with `source .venv/bin/activate` before running the same pip and Streamlit commands. The CPU PyTorch index avoids installing GPU runtime dependencies. See the [demo guide](docs/demo.md) for supported file formats.

## Python API

```python
import numpy as np
from myoe import (
    ContinuousPredictor,
    StreamingSession,
    assess_calibration_quality,
    assess_recording_quality,
    load_model,
    load_numpy_model,
    load_pretrained,
    personalize,
    predict_recording,
    preprocess,
    save_model,
)

source = load_pretrained()
# One 5-second, 2048 Hz recording per gesture, with channels F1–F16
# in order and samples in physical millivolts.
recordings = np.load("calibration.npy", allow_pickle=False)  # (16, 10240, 16)
windows = np.concatenate([preprocess(recording) for recording in recordings])
labels = np.repeat(np.arange(1, 17), 39)
model = personalize(source, windows, labels, mode="standard", seed=2101)  # or mode="fast"
cal_report = assess_calibration_quality(recordings, np.arange(1, 17), model=model)
query = np.load("query.npy", allow_pickle=False)             # (10240, 16)
rec_report = assess_recording_quality(query)                 # strictly diagnostic
prediction = predict_recording(model, query)                 # stateless v0.1.0 API
causal = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45).predict_recording(query)
print(prediction["labels"], causal.coverage, rec_report.status, cal_report.status)
save_model(model, "personalized.npz")
restored = load_model("personalized.npz")

# Zero-PyTorch pure-NumPy inference & software chunk streaming (no hardware connection)
np_model = load_numpy_model("personalized.npz")
session = StreamingSession(np_model, smoothing_alpha=0.5, min_confidence=0.45)
steps = session.push_samples(query[1024:9216].T)             # arbitrary (16, n_samples) chunks
```

Preprocessing crops each recording to `[0.5, 4.5)` seconds, forms 200 ms windows at 100 ms strides, and computes 20 RMS bins per channel. Each recording yields 39 windows. Recordings must match the sampling rate, units and channel order described in [technical details](docs/technical.md).

## Evidence and scope

The Session 1 exploratory study and prospective Session 2 study used 18 source participants and 25 separate target participants. Session 2 involved the same targets on a later day. Its participant-level mean macro-F1 for E was 0.6846 with one calibration repetition and 0.7786 with three. These are averages across draws and seeds, not measured results for a single shipped seed. See the [model card](docs/model-card.md) and [benchmark record](docs/benchmarks.md).

An earlier CPU test of E reported a 0.481 ms median for preprocessing and inference per window on one development laptop and a personalized payload of 43,781 bytes. That historical measurement used a 12-source E checkpoint, one support window and one CPU thread. Package-specific measurements and their conditions are recorded in [release verification](docs/release-verification.md). Actual timings depend on the machine and numerical libraries.

On the same Ryzen 5 development laptop, the packaged E-18 implementation took a median 0.849 ms for one synthetic window including preprocessing and probability inference. One single-threaded synthetic calibration run took 19.03 seconds for the full 2,000 updates and final-head fit. The personalized NPZ contained 9,008 parameters and occupied 42,800 bytes. These are software measurements on fabricated inputs, not recognition results. See [release verification](docs/release-verification.md) for p95 and measurement details.

An exploratory GRABMyo Session 1 benchmark of `mode="fast"` (`truncated_1000`, 1,000 updates on the same 2,000-step cosine schedule) against `mode="standard"` recommends `fast` primarily for 1-shot/interactive calibration (all-seeds mean macro-F1 delta `-0.0019`, `0/25` participants `< -0.01`, ~1.72×–1.93× faster), while keeping `standard` as the default for multi-repetition calibration (3-shot all-seeds mean delta `-0.0059`, `7/25` `< -0.01`). In the same exploratory Session 1 study, causal logit EMA (`alpha=0.5`) improved macro-F1 by +0.027 (1-shot) / +0.029 (3-shot) and cut flip rate from 20.8%→11.3% (1-shot) and 16.6%→8.8% (3-shot), with 100 ms median (500–600 ms P90) algorithmic step-response lag on synthetic A→B concatenations (not physiological transition validation); `max_prob >= 0.45` abstention yielded 80.0% global / 49.2% min-class coverage at 73.7% selective accuracy (1-shot) and 87.4% / 64.5% at 81.0% (3-shot). Signal quality diagnostics (`assess_recording_quality`, `assess_calibration_quality`) are strictly advisory and achieved 0.00% clean false-positive rate across 2,800 GRABMyo Session 1 recordings. On the Ryzen 5 development laptop (Python 3.14.4, PyTorch 2.15.0+cpu, one CPU thread, synthetic inputs), `benchmarks/latency.py` measured `25.17 s` for `standard` vs. `10.58 s` for `fast` (`2.38×` speedup), `0.018 ms` median causal post-processing overhead (`0.232 ms` end-to-end `update_window`), `2.62 ms` median `assess_recording_quality`, and `43,084` vs. `43,093` bytes with persisted schedule metadata. These synthetic timings are software measurements, not recognition outcomes. See [model card](docs/model-card.md) and [benchmark record](docs/benchmarks.md).

## Project status

MyoE `v0.2.0` builds on the verified `v0.1.0` core while preserving bit-for-bit `v0.1.0` default behavior. See [CHANGELOG.md](CHANGELOG.md), [attribution](NOTICE.md), and the [release verification record](docs/release-verification.md).
