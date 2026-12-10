"""Arbitrary-chunk ring-buffer streaming pipeline for MyoE (software only)."""
from __future__ import annotations

from typing import Literal

import numpy as np

from .numpy_runtime import (
    NUM_CHANNELS,
    SAMPLE_RATE,
    NumPyMyoEModel,
    preprocess_window_numpy,
    window_bin_edges,
)
from .temporal import ContinuousPredictor, StepPrediction, TemporalConfig

_BUFFER_CAPACITY = 2048  # 1.0 s at 2048 Hz (> 4x max 410-sample window length)
_MAX_SLICE = _BUFFER_CAPACITY // 2


def _to_numpy_model(model) -> NumPyMyoEModel:
    if isinstance(model, NumPyMyoEModel):
        return model
    state = {k: v.detach().cpu().numpy().copy() for k, v in model.encoder.state_dict().items()}
    return NumPyMyoEModel(state, weights=model.weights, bias=model.bias, metadata=model.metadata)


def _quick_window_flags(win_raw: np.ndarray) -> tuple[str, ...]:
    """Lightweight per-window advisory flags (no signal mutation)."""
    flags: list[str] = []
    if not np.isfinite(win_raw).all():
        flags.append("non_finite")
        return tuple(flags)
    diffs = np.abs(np.diff(win_raw, axis=0))
    if np.any(np.mean(diffs <= 1e-6, axis=0) > 0.25):
        flags.append("channel_flatline")
    ch_rms = np.sqrt(np.mean(win_raw ** 2, axis=0, dtype=np.float64))
    med = float(np.median(ch_rms))
    if med > 0.0 and np.any(ch_rms / med > 6.0):
        flags.append("rail_spike")
    return tuple(flags)


class StreamingSession:
    """Chunk-based ring-buffer streamer with exact MyoE 200 ms / 100 ms hop timing.

    Note: This is a software streaming pipeline for recorded or simulated sEMG
    chunks; it does not connect to physical sEMG acquisition hardware.
    """

    def __init__(
        self,
        model,
        *,
        smoothing_alpha: float | None = 0.5,
        min_confidence: float | None = 0.45,
        min_dwell: int = 1,
        config: TemporalConfig | None = None,
        backend: Literal["auto", "numpy", "torch"] = "auto",
        check_window_quality: bool = False,
    ):
        if backend not in ("auto", "numpy", "torch"):
            raise ValueError("backend must be 'auto', 'numpy', or 'torch'")
        if isinstance(model, NumPyMyoEModel):
            if backend == "torch":
                raise ValueError("Cannot use backend='torch' with a NumPyMyoEModel")
            active_model = model
        else:
            from .core import MyoEModel
            if not isinstance(model, MyoEModel):
                raise TypeError("Expected a MyoEModel or NumPyMyoEModel")
            if model.weights is None or model.bias is None:
                raise ValueError("Fit a calibration head or personalize before streaming")
            active_model = _to_numpy_model(model) if backend in ("auto", "numpy") else model

        self.model = active_model
        self.sample_rate = SAMPLE_RATE
        self.num_channels = NUM_CHANNELS
        self.check_window_quality = bool(check_window_quality)
        self.predictor = ContinuousPredictor(
            active_model,
            smoothing_alpha=smoothing_alpha,
            min_confidence=min_confidence,
            min_dwell=min_dwell,
            config=config,
        )
        self._ring = np.zeros((_BUFFER_CAPACITY, NUM_CHANNELS), dtype=np.float64)
        self._write_pos = 0
        self._total_samples = 0
        self._next_hop = 0
        self.window_quality_flags: list[tuple[int, tuple[str, ...]]] = []

    def reset(self) -> None:
        """Clear ring buffer, hop counter, quality flags, and causal temporal state."""
        self._ring.fill(0.0)
        self._write_pos = 0
        self._total_samples = 0
        self._next_hop = 0
        self.window_quality_flags.clear()
        self.predictor.reset()

    def _extract_window(self, start_idx: int, end_idx: int) -> np.ndarray:
        win_len = end_idx - start_idx
        age = self._total_samples - start_idx
        buf_start = (self._write_pos - age) % _BUFFER_CAPACITY
        if buf_start + win_len <= _BUFFER_CAPACITY:
            return self._ring[buf_start : buf_start + win_len]
        first = _BUFFER_CAPACITY - buf_start
        return np.concatenate((self._ring[buf_start:], self._ring[: win_len - first]), axis=0)

    def push_samples(self, chunk: np.ndarray) -> list[StepPrediction]:
        """Push an arbitrary (16, n_samples) physical-mV chunk and return any ready StepPredictions."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != NUM_CHANNELS:
            raise ValueError(f"Expected chunk with shape ({NUM_CHANNELS}, n_samples)")
        n_total = arr.shape[1]
        if n_total == 0:
            return []

        samples = np.ascontiguousarray(arr.T)  # (n_total, 16)
        outputs: list[StepPrediction] = []
        offset = 0
        while offset < n_total:
            part = samples[offset : offset + _MAX_SLICE]
            n = len(part)
            end_pos = self._write_pos + n
            if end_pos <= _BUFFER_CAPACITY:
                self._ring[self._write_pos : end_pos] = part
            else:
                first = _BUFFER_CAPACITY - self._write_pos
                self._ring[self._write_pos :] = part[:first]
                self._ring[: n - first] = part[first:]
            self._write_pos = end_pos % _BUFFER_CAPACITY
            self._total_samples += n
            offset += n

            while True:
                edges = window_bin_edges(self._next_hop)
                end_idx = edges[-1]
                if self._total_samples < end_idx:
                    break
                start_idx = edges[0]
                win_raw = self._extract_window(start_idx, end_idx)
                if self.check_window_quality:
                    flags = _quick_window_flags(win_raw)
                    if flags:
                        self.window_quality_flags.append((self._next_hop, flags))
                local_edges = [e - start_idx for e in edges]
                features = preprocess_window_numpy(win_raw, local_edges, feature_set=self.model.feature_set)
                outputs.append(self.predictor.update_window(features))
                self._next_hop += 1

        return outputs
