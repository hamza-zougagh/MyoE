"""Causal temporal smoothing, dwell filtering, and confidence abstention."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .numpy_runtime import NumPyMyoEModel, preprocess_recording_numpy


@dataclass(frozen=True)
class TemporalConfig:
    """Configuration for causal window-by-window prediction."""
    smoothing_alpha: float | None = 0.5
    min_confidence: float | None = 0.45
    min_dwell: int = 1

    def __post_init__(self):
        if self.smoothing_alpha is not None:
            if (isinstance(self.smoothing_alpha, bool) or
                    not isinstance(self.smoothing_alpha, (int, float)) or
                    not math.isfinite(self.smoothing_alpha) or
                    not (0.0 < float(self.smoothing_alpha) <= 1.0)):
                raise ValueError("smoothing_alpha must be None or in (0, 1]")
        if self.min_confidence is not None:
            if (isinstance(self.min_confidence, bool) or
                    not isinstance(self.min_confidence, (int, float)) or
                    not math.isfinite(self.min_confidence) or
                    not (0.0 <= float(self.min_confidence) <= 1.0)):
                raise ValueError("min_confidence must be None or in [0, 1]")
        if isinstance(self.min_dwell, bool) or not isinstance(self.min_dwell, int) or self.min_dwell < 1:
            raise ValueError("min_dwell must be an integer >= 1")


@dataclass(frozen=True)
class StepPrediction:
    """Output for a single causal window update."""
    predicted_label: int | None
    raw_label: int
    abstained: bool
    confidence: float
    probabilities: np.ndarray
    smoothed_logits: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_label": self.predicted_label,
            "raw_label": self.raw_label,
            "abstained": self.abstained,
            "confidence": self.confidence,
            "probabilities": self.probabilities.tolist(),
            "smoothed_logits": self.smoothed_logits.tolist(),
        }


@dataclass(frozen=True)
class RecordingTemporalPrediction:
    """Structured causal predictions and summary metrics over a recording."""
    steps: list[StepPrediction]
    predicted_labels: list[int | None]
    raw_labels: np.ndarray
    abstained: np.ndarray
    confidences: np.ndarray
    probabilities: np.ndarray
    smoothed_logits: np.ndarray
    coverage: float
    abstain_rate: float
    flip_rate: float
    raw_flip_rate: float
    majority_label: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_labels": list(self.predicted_labels),
            "raw_labels": self.raw_labels.tolist(),
            "abstained": self.abstained.tolist(),
            "confidences": self.confidences.tolist(),
            "coverage": self.coverage,
            "abstain_rate": self.abstain_rate,
            "flip_rate": self.flip_rate,
            "raw_flip_rate": self.raw_flip_rate,
            "majority_label": self.majority_label,
        }


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _flip_rate(labels: list[int]) -> float:
    if len(labels) < 2:
        return 0.0
    flips = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b)
    return float(flips / (len(labels) - 1))


class ContinuousPredictor:
    """Stateful causal predictor with logit EMA, dwell filtering, and abstention."""

    def __init__(
        self,
        model,
        *,
        smoothing_alpha: float | None = 0.5,
        min_confidence: float | None = 0.45,
        min_dwell: int = 1,
        config: TemporalConfig | None = None,
    ):
        is_numpy = isinstance(model, NumPyMyoEModel)
        if not is_numpy:
            from .core import MyoEModel
            if not isinstance(model, MyoEModel):
                raise TypeError("Expected a MyoEModel or NumPyMyoEModel")
        if model.weights is None or model.bias is None:
            raise ValueError("Fit a calibration head or personalize before prediction")
        self.model = model
        self._is_numpy = is_numpy
        self._in_channels = int(model.in_channels)
        self._feature_set = model.feature_set
        self.config = config if config is not None else TemporalConfig(
            smoothing_alpha=smoothing_alpha,
            min_confidence=min_confidence,
            min_dwell=min_dwell,
        )
        self._alpha = 1.0 if self.config.smoothing_alpha is None else float(self.config.smoothing_alpha)
        self._min_conf = 0.0 if self.config.min_confidence is None else float(self.config.min_confidence)
        self._min_dwell = int(self.config.min_dwell)
        self._weights_t = np.ascontiguousarray(model.weights.T, dtype=np.float64)
        self._bias = np.ascontiguousarray(model.bias, dtype=np.float64)
        self._ema_logits: np.ndarray | None = None
        self._committed_label: int | None = None
        self._candidate_label: int | None = None
        self._candidate_count: int = 0

    def reset(self) -> None:
        """Reset causal EMA and dwell state at trial or session boundaries."""
        self._ema_logits = None
        self._committed_label = None
        self._candidate_label = None
        self._candidate_count = 0

    def _window_to_logits(self, window_or_features: np.ndarray) -> np.ndarray:
        arr = np.asarray(window_or_features)
        if arr.ndim == 2 and arr.shape == (self._in_channels, 20):
            x = np.ascontiguousarray(arr, dtype=np.float32)
            if not np.isfinite(x).all():
                raise ValueError(f"Expected finite window features with shape ({self._in_channels}, 20)")
            if self._is_numpy:
                return self.model.logits_from_windows(x)[0]
            import torch
            with torch.inference_mode():
                feat = self.model.encoder(torch.from_numpy(x[None])).numpy()[0].astype(np.float64)
            return feat @ self._weights_t + self._bias
        if arr.ndim == 3 and arr.shape == (1, self._in_channels, 20):
            return self._window_to_logits(arr[0])
        if arr.ndim == 1 and arr.shape == (64,):
            feat = np.asarray(arr, dtype=np.float64)
            if not np.isfinite(feat).all():
                raise ValueError("Expected finite 64-D embedding features")
            return feat @ self._weights_t + self._bias
        if arr.ndim == 2 and arr.shape == (1, 64):
            return self._window_to_logits(arr[0])
        raise ValueError(f"Expected a single preprocessed window ({self._in_channels}, 20) or 64-D embedding (64,)")

    def _step_from_logits(self, raw_logits: np.ndarray) -> StepPrediction:
        if self._ema_logits is None or self._alpha == 1.0:
            smoothed = raw_logits.copy()
        else:
            smoothed = self._alpha * raw_logits + (1.0 - self._alpha) * self._ema_logits
        self._ema_logits = smoothed

        probs = _softmax_1d(smoothed)
        raw_label = int(np.argmax(raw_logits)) + 1
        smoothed_label = int(np.argmax(smoothed)) + 1
        confidence = float(np.max(probs))

        if self._min_dwell == 1:
            self._committed_label = smoothed_label
            self._candidate_label = None
            self._candidate_count = 0
        else:
            if self._committed_label is None:
                self._committed_label = smoothed_label
                self._candidate_label = None
                self._candidate_count = 0
            elif smoothed_label == self._committed_label:
                self._candidate_label = None
                self._candidate_count = 0
            else:
                if smoothed_label == self._candidate_label:
                    self._candidate_count += 1
                else:
                    self._candidate_label = smoothed_label
                    self._candidate_count = 1
                if self._candidate_count >= self._min_dwell:
                    self._committed_label = smoothed_label
                    self._candidate_label = None
                    self._candidate_count = 0

        abstained = bool(self._min_conf > 0.0 and confidence < self._min_conf)
        predicted_label = None if abstained else self._committed_label
        return StepPrediction(
            predicted_label=predicted_label,
            raw_label=raw_label,
            abstained=abstained,
            confidence=confidence,
            probabilities=probs,
            smoothed_logits=smoothed.copy(),
        )

    def update_window(self, raw_window_or_features: np.ndarray) -> StepPrediction:
        """Process one window causally and return its structured step prediction."""
        raw_logits = self._window_to_logits(raw_window_or_features)
        return self._step_from_logits(raw_logits)

    def predict_recording(
        self,
        recording: np.ndarray,
        *,
        sample_rate: int = 2048,
        reset: bool = True,
    ) -> RecordingTemporalPrediction:
        """Run causal prediction over all 39 windows of a 5-second recording."""
        if reset:
            self.reset()
        windows = preprocess_recording_numpy(recording, sample_rate=sample_rate, feature_set=self._feature_set)
        if self._is_numpy:
            logits_batch = self.model.logits_from_windows(windows)
        else:
            from .core import _features
            logits_batch = _features(self.model.encoder, windows) @ self._weights_t + self._bias
        steps = [self._step_from_logits(logits_batch[i]) for i in range(len(logits_batch))]

        predicted_labels = [step.predicted_label for step in steps]
        raw_labels = np.asarray([step.raw_label for step in steps], dtype=np.int64)
        abstained = np.asarray([step.abstained for step in steps], dtype=bool)
        confidences = np.asarray([step.confidence for step in steps], dtype=np.float64)
        probabilities = np.stack([step.probabilities for step in steps], axis=0)
        smoothed_logits = np.stack([step.smoothed_logits for step in steps], axis=0)

        abstain_rate = float(np.mean(abstained))
        coverage = float(1.0 - abstain_rate)
        emitted = [label for label in predicted_labels if label is not None]
        flip_rate = _flip_rate(emitted)
        raw_flip_rate = _flip_rate(raw_labels.tolist())

        if emitted:
            counts = np.bincount(np.asarray(emitted, dtype=np.int64), minlength=17)
            majority_label: int | None = int(np.argmax(counts[1:]) + 1)
        else:
            majority_label = None

        return RecordingTemporalPrediction(
            steps=steps,
            predicted_labels=predicted_labels,
            raw_labels=raw_labels,
            abstained=abstained,
            confidences=confidences,
            probabilities=probabilities,
            smoothed_logits=smoothed_logits,
            coverage=coverage,
            abstain_rate=abstain_rate,
            flip_rate=flip_rate,
            raw_flip_rate=raw_flip_rate,
            majority_label=majority_label,
        )
