# MyoE

**Lightweight cross-user sEMG gesture recognition and personalization.** MyoE adapts a source-pretrained convolutional encoder to a user's labeled calibration recordings and reconstructs a 16-gesture classifier. It runs on CPU and takes 16 forearm channels.

This research prototype operates on recorded sEMG. It has not been clinically validated and does not control a prosthesis or connect to live hardware.

![MyoE recorded-signal demo using synthetic data](docs/demo-screenshot.png)

## Architecture

```mermaid
flowchart LR
  A["32 channels (16 RMS + 16 WL) × 20 bins"] --> B["Conv1d 32→32 · GroupNorm · ReLU"]
  B --> C["Conv1d 32→64 · GroupNorm · ReLU"]
  C --> D["Temporal mean · L2 normalization"]
  D --> E["64-dimensional embedding"]
  E --> F["Calibration-only 16-class linear head"]
```

In `v0.3.0`, the default `rms_wl32` source encoder contains 9,504 parameters (10,544 including its affine head). Legacy `v0.1.0`/`v0.2.0` 16-channel `rms16` personalized archives (7,968 / 9,008 parameters) remain fully supported via automatic channel inference. Standard personalization (`mode="standard"`, default) performs 2,000 updates on labeled calibration examples, then refits the final head using only calibration examples. Optional Fast personalization (`mode="fast"`) runs 1,000 updates on the same 2,000-step warmup-plus-cosine schedule before refitting the head. The source checkpoint requires a fitted head before prediction.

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

Preprocessing crops each recording to `[0.5, 4.5)` seconds, forms 200 ms windows at 100 ms strides, and computes 20 RMS bins + 20 Waveform Length bins per channel (`rms_wl32`, 32×20 per window; legacy `feature_set="rms16"` yields 16×20). Each recording yields 39 windows. Recordings must match the sampling rate, units and channel order described in [technical details](docs/technical.md).

## Evidence and scope

In multi-seed GRABMyo evaluations (seeds 2101–2103, 18 source participants → 25 source-disjoint targets, Standard `T=2000`), `v0.3.0` `rms_wl32` achieved 3-seed mean macro-F1 of **0.6686** (1-shot, `+0.0240` vs. `rms16` `0.6447`) and **0.7753** (3-shot, `+0.0277` vs. `0.7476`) on Session 1, and **0.7053** (1-shot, `+0.0207` vs. `0.6846`) and **0.8019** (3-shot, `+0.0233` vs. `0.7786`) on Session 2. Session 2 evaluates the same 25 previously examined targets on another recording day (cross-session consistency evidence, not an untouched cohort). These are 3-seed averages across draws, not measured results for a single shipped seed. See the [model card](docs/model-card.md) and [benchmark record](docs/benchmarks.md).

On the Ryzen 5 development laptop (Windows 11, Python 3.14.4, PyTorch 2.15.0+cpu, one CPU thread, synthetic inputs), `v0.3.0` `benchmarks/latency.py` measured **19.44 s** (`standard`, 1t; **12.86 s** at 2t) vs. **8.54 s** (`fast`, 1t; **6.39 s** at 2t), single-window `rms_wl32` preprocessing+inference of **1.194 ms** (PyTorch) vs. **0.728 ms** (zero-PyTorch pure NumPy), **56.93 ms** per 4 s `StreamingSession` stream in 32-sample chunks (**1.460 ms/hop**, **70.3× real-time**, software streaming only), **2.604 ms** for `assess_recording_quality`, and **49,282–49,291 bytes** for personalized `.npz` archives (10,544 parameters). These synthetic timings are software measurements on fabricated inputs, not recognition or clinical outcomes. See [benchmark record](docs/benchmarks.md) and [release verification](docs/release-verification.md).

## Project status

MyoE `v0.3.0` upgrades the default encoder to `rms_wl32` (32 channels, 9,504 encoder / 10,544 total parameters) with accelerated CPU personalization, a zero-PyTorch pure-NumPy inference runtime, and `StreamingSession` chunk streaming while maintaining 100% backward-compatible loading of legacy `v0.1.0`/`v0.2.0` `rms16` archives. See [CHANGELOG.md](CHANGELOG.md), [attribution](NOTICE.md), and the [release verification record](docs/release-verification.md).
