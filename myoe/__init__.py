"""MyoE: lightweight cross-user sEMG gesture recognition and personalization."""
from __future__ import annotations

from .numpy_runtime import (
    NumPyMyoEModel,
    load_numpy_model,
    preprocess_recording_numpy,
    preprocess_window_numpy,
)
from .streaming import StreamingSession
from .temporal import (
    ContinuousPredictor,
    RecordingTemporalPrediction,
    StepPrediction,
    TemporalConfig,
)

__version__ = "0.3.0"

_CORE_EXPORTS = frozenset({
    "MyoEModel",
    "fit_head",
    "load_model",
    "load_pretrained",
    "load_pretrained_encoder",
    "personalize",
    "predict_recording",
    "predict_windows",
    "preprocess",
    "save_model",
})
_QUALITY_EXPORTS = frozenset({
    "CalibrationQualityReport",
    "QualityIssue",
    "QualityThresholds",
    "RecordingQualityReport",
    "assess_calibration_quality",
    "assess_recording_quality",
})

__all__ = [
    "__version__",
    "MyoEModel",
    "load_pretrained",
    "load_pretrained_encoder",
    "preprocess",
    "personalize",
    "fit_head",
    "predict_windows",
    "predict_recording",
    "save_model",
    "load_model",
    "NumPyMyoEModel",
    "load_numpy_model",
    "preprocess_recording_numpy",
    "preprocess_window_numpy",
    "TemporalConfig",
    "StepPrediction",
    "RecordingTemporalPrediction",
    "ContinuousPredictor",
    "StreamingSession",
    "QualityThresholds",
    "QualityIssue",
    "RecordingQualityReport",
    "CalibrationQualityReport",
    "assess_recording_quality",
    "assess_calibration_quality",
]


def __getattr__(name: str):
    if name in _CORE_EXPORTS:
        from . import core
        return getattr(core, name)
    if name in _QUALITY_EXPORTS:
        from . import quality
        return getattr(quality, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
