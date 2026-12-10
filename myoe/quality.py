"""Strictly diagnostic signal and calibration quality checks (no signal mutation)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from .numpy_runtime import NumPyMyoEModel, preprocess_recording_numpy, sample_index as _sample_index

QualityStatus = Literal["ok", "warning", "error"]
IssueSeverity = Literal["warning", "error"]

_CROP_START = _sample_index(Fraction(1, 2))
_CROP_END = _sample_index(Fraction(9, 2))


@dataclass(frozen=True)
class QualityThresholds:
    """GRABMyo Session 1 calibrated diagnostic thresholds (physical mV, 0.5–4.5 s crop)."""
    rms_min_mv: float = 0.002
    rel_rms_min: float = 0.10
    rel_rms_max: float = 6.0
    flatline_frac_max: float = 0.25
    flatline_diff_eps_mv: float = 1e-6
    clip_plateau_frac_max: float = 0.05
    clip_rail_rel_tol: float = 1e-4
    dc_to_rms_warn: float = 0.05
    one_shot_margin_min: float = 0.20
    multi_shot_margin_min: float = 0.12


@dataclass(frozen=True)
class QualityIssue:
    """A single advisory or error diagnostic finding."""
    severity: IssueSeverity
    code: str
    message: str
    channel: int | None = None
    recording_index: int | None = None
    metric_value: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "channel": self.channel,
            "recording_index": self.recording_index,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class RecordingQualityReport:
    """Per-recording diagnostic report across 16 forearm channels."""
    status: QualityStatus
    issues: list[QualityIssue]
    flagged_channels: list[int]
    channel_metrics: dict[str, list[float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "issues": [issue.to_dict() for issue in self.issues],
            "flagged_channels": list(self.flagged_channels),
            "channel_metrics": {k: list(v) for k, v in self.channel_metrics.items()},
        }


@dataclass(frozen=True)
class CalibrationQualityReport:
    """Diagnostic report across a calibration set and optional personalized model."""
    status: QualityStatus
    issues: list[QualityIssue]
    recording_reports: list[RecordingQualityReport]
    flagged_recordings: list[int]
    gesture_counts: dict[int, int]
    missing_gestures: list[int]
    mean_cosine_margin: float | None
    separability_threshold: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "issues": [issue.to_dict() for issue in self.issues],
            "recording_reports": [report.to_dict() for report in self.recording_reports],
            "flagged_recordings": list(self.flagged_recordings),
            "gesture_counts": dict(self.gesture_counts),
            "missing_gestures": list(self.missing_gestures),
            "mean_cosine_margin": self.mean_cosine_margin,
            "separability_threshold": self.separability_threshold,
        }


def _status_from_issues(issues: list[QualityIssue]) -> QualityStatus:
    if any(issue.severity == "error" for issue in issues):
        return "error"
    if any(issue.severity == "warning" for issue in issues):
        return "warning"
    return "ok"


def assess_recording_quality(
    recording: np.ndarray,
    *,
    sample_rate: int = 2048,
    thresholds: QualityThresholds | None = None,
) -> RecordingQualityReport:
    """Assess a 5-second, 16-channel recording without modifying or dropping data."""
    if sample_rate != 2048:
        raise ValueError("Expected 2048 Hz samples")
    x = np.asarray(recording, dtype=np.float64)
    if x.ndim != 2 or x.shape != (10240, 16):
        raise ValueError("Expected (10240, 16) physical-mV samples")
    cfg = thresholds if thresholds is not None else QualityThresholds()

    issues: list[QualityIssue] = []
    flagged: set[int] = set()

    non_finite_counts = np.sum(~np.isfinite(x), axis=0)
    cropped = x[_CROP_START:_CROP_END]

    rms_mv = np.full(16, np.nan, dtype=np.float64)
    flatline_frac = np.full(16, np.nan, dtype=np.float64)
    clip_plateau_frac = np.full(16, np.nan, dtype=np.float64)
    dc_to_rms = np.full(16, np.nan, dtype=np.float64)

    for ch in range(16):
        ch_num = ch + 1
        nf_count = int(non_finite_counts[ch])
        if nf_count > 0:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="error",
                code="non_finite",
                message=f"Channel F{ch_num} contains {nf_count} non-finite sample(s) (NaN/Inf).",
                channel=ch_num,
                metric_value=float(nf_count),
                threshold=0.0,
            ))
            continue

        sig = cropped[:, ch]
        rms = float(np.sqrt(np.mean(sig ** 2, dtype=np.float64)))
        rms_mv[ch] = rms

        diffs = np.abs(np.diff(sig))
        flat_frac = float(np.mean(diffs <= cfg.flatline_diff_eps_mv))
        flatline_frac[ch] = flat_frac

        s_min = float(np.min(sig))
        s_max = float(np.max(sig))
        span = s_max - s_min
        if span > cfg.flatline_diff_eps_mv:
            tol = cfg.clip_rail_rel_tol * max(abs(s_max), abs(s_min))
            hi_mask = (s_max - sig) <= tol
            lo_mask = (sig - s_min) <= tol
            hi_count = int(np.sum(hi_mask))
            lo_count = int(np.sum(lo_mask))
            rail_hits = (hi_count if hi_count >= 2 else 0) + (lo_count if lo_count >= 2 else 0)
            clip_frac = float(rail_hits / len(sig))
        else:
            clip_frac = 0.0
        clip_plateau_frac[ch] = clip_frac

        dc_ratio = float(abs(np.mean(sig, dtype=np.float64)) / rms) if rms > 0.0 else 0.0
        dc_to_rms[ch] = dc_ratio

    finite_rms = rms_mv[np.isfinite(rms_mv)]
    median_rms = float(np.median(finite_rms)) if len(finite_rms) > 0 else 0.0
    rel_rms = np.full(16, np.nan, dtype=np.float64)
    for ch in range(16):
        if np.isfinite(rms_mv[ch]):
            rel_rms[ch] = float(rms_mv[ch] / median_rms) if median_rms > 0.0 else 0.0

    for ch in range(16):
        if non_finite_counts[ch] > 0:
            continue
        ch_num = ch + 1
        if rms_mv[ch] < cfg.rms_min_mv:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="error",
                code="channel_dropout",
                message=f"Channel F{ch_num} RMS is {rms_mv[ch]:.5f} mV (< {cfg.rms_min_mv} mV), indicating dropout or dead channel.",
                channel=ch_num,
                metric_value=float(rms_mv[ch]),
                threshold=cfg.rms_min_mv,
            ))
        if rel_rms[ch] < cfg.rel_rms_min:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="error",
                code="low_relative_rms",
                message=f"Channel F{ch_num} relative RMS is {rel_rms[ch]:.3f}x median (< {cfg.rel_rms_min}x), indicating severe low amplitude.",
                channel=ch_num,
                metric_value=float(rel_rms[ch]),
                threshold=cfg.rel_rms_min,
            ))
        if rel_rms[ch] > cfg.rel_rms_max:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="error",
                code="high_relative_rms",
                message=f"Channel F{ch_num} relative RMS is {rel_rms[ch]:.2f}x median (> {cfg.rel_rms_max}x), indicating a spike or high-impedance anomaly that corrupts global RMS normalization.",
                channel=ch_num,
                metric_value=float(rel_rms[ch]),
                threshold=cfg.rel_rms_max,
            ))
        if flatline_frac[ch] > cfg.flatline_frac_max:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="error",
                code="channel_flatline",
                message=f"Channel F{ch_num} flatline fraction is {flatline_frac[ch]:.1%} (> {cfg.flatline_frac_max:.0%}), indicating a detached or flatlined electrode.",
                channel=ch_num,
                metric_value=float(flatline_frac[ch]),
                threshold=cfg.flatline_frac_max,
            ))
        if clip_plateau_frac[ch] > cfg.clip_plateau_frac_max:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="warning",
                code="rail_clipping",
                message=f"Channel F{ch_num} rail-plateau fraction is {clip_plateau_frac[ch]:.1%} (> {cfg.clip_plateau_frac_max:.0%}), indicating clipping or saturation.",
                channel=ch_num,
                metric_value=float(clip_plateau_frac[ch]),
                threshold=cfg.clip_plateau_frac_max,
            ))
        if dc_to_rms[ch] > cfg.dc_to_rms_warn:
            flagged.add(ch_num)
            issues.append(QualityIssue(
                severity="warning",
                code="elevated_dc_offset",
                message=f"Channel F{ch_num} DC-to-RMS ratio is {dc_to_rms[ch]:.3f} (> {cfg.dc_to_rms_warn}), indicating elevated DC offset.",
                channel=ch_num,
                metric_value=float(dc_to_rms[ch]),
                threshold=cfg.dc_to_rms_warn,
            ))

    channel_metrics = {
        "rms_mv": [float(v) for v in rms_mv],
        "rel_rms": [float(v) for v in rel_rms],
        "flatline_frac": [float(v) for v in flatline_frac],
        "clip_plateau_frac": [float(v) for v in clip_plateau_frac],
        "dc_to_rms": [float(v) for v in dc_to_rms],
        "non_finite_count": [float(v) for v in non_finite_counts],
    }
    return RecordingQualityReport(
        status=_status_from_issues(issues),
        issues=issues,
        flagged_channels=sorted(flagged),
        channel_metrics=channel_metrics,
    )


def _embedding_cosine_margin(
    recordings: np.ndarray,
    labels: np.ndarray,
    model,
    sample_rate: int,
) -> float | None:
    windows_list = []
    window_labels_list = []
    for rec, label in zip(recordings, labels):
        if not np.isfinite(rec).all():
            continue
        windows_list.append(preprocess_recording_numpy(rec, sample_rate=sample_rate, feature_set=model.feature_set))
        window_labels_list.append(np.full(39, int(label), dtype=np.int64))
    if not windows_list:
        return None
    windows = np.concatenate(windows_list, axis=0)
    w_labels = np.concatenate(window_labels_list, axis=0)
    unique_classes = sorted(set(w_labels.tolist()))
    if len(unique_classes) < 2:
        return None

    if isinstance(model, NumPyMyoEModel):
        embeddings = model.encode(windows)
    else:
        from .core import _features
        embeddings = _features(model.encoder, windows)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = np.divide(embeddings, np.where(norms > 0, norms, 1.0))

    centroids = {}
    for cls in unique_classes:
        c = np.mean(embeddings[w_labels == cls], axis=0)
        c_norm = float(np.linalg.norm(c))
        centroids[cls] = c / c_norm if c_norm > 0 else c

    centroid_matrix = np.stack([centroids[cls] for cls in unique_classes], axis=0)
    class_to_idx = {cls: i for i, cls in enumerate(unique_classes)}
    sims = embeddings @ centroid_matrix.T
    margins = []
    for i, cls in enumerate(w_labels.tolist()):
        own_idx = class_to_idx[cls]
        own_sim = sims[i, own_idx]
        other_sim = np.max(np.delete(sims[i], own_idx))
        margins.append(float(own_sim - other_sim))
    return float(np.mean(margins))


def assess_calibration_quality(
    recordings: np.ndarray,
    labels: np.ndarray,
    *,
    model=None,
    sample_rate: int = 2048,
    thresholds: QualityThresholds | None = None,
) -> CalibrationQualityReport:
    """Assess calibration recordings, class balance, and optional embedding separability."""
    recs = np.asarray(recordings, dtype=np.float64)
    if recs.ndim != 3 or recs.shape[1:] != (10240, 16) or len(recs) == 0:
        raise ValueError("Expected calibration recordings with shape (N, 10240, 16)")
    y = np.asarray(labels)
    if y.shape != (len(recs),):
        raise ValueError("Expected calibration labels with shape (N,)")
    if model is not None and not isinstance(model, NumPyMyoEModel):
        from .core import MyoEModel
        if not isinstance(model, MyoEModel):
            raise TypeError("Expected a MyoEModel, NumPyMyoEModel, or None")

    cfg = thresholds if thresholds is not None else QualityThresholds()
    issues: list[QualityIssue] = []
    recording_reports: list[RecordingQualityReport] = []
    flagged_recordings: list[int] = []

    for idx in range(len(recs)):
        report = assess_recording_quality(recs[idx], sample_rate=sample_rate, thresholds=cfg)
        recording_reports.append(report)
        if report.status != "ok":
            flagged_recordings.append(idx)
            for issue in report.issues:
                issues.append(QualityIssue(
                    severity=issue.severity,
                    code=issue.code,
                    message=f"Recording {idx}: {issue.message}",
                    channel=issue.channel,
                    recording_index=idx,
                    metric_value=issue.metric_value,
                    threshold=issue.threshold,
                ))

    valid_labels = np.issubdtype(y.dtype, np.integer) and bool(np.all((y >= 1) & (y <= 16)))
    gesture_counts: dict[int, int] = {}
    if not valid_labels:
        issues.append(QualityIssue(
            severity="error",
            code="invalid_labels",
            message="Calibration labels must be integers in the range 1 through 16.",
        ))
        missing_gestures = list(range(1, 17))
    else:
        y_int = y.astype(np.int64)
        for g in range(1, 17):
            count = int(np.count_nonzero(y_int == g))
            if count > 0:
                gesture_counts[g] = count
        missing_gestures = [g for g in range(1, 17) if g not in gesture_counts]
        if missing_gestures:
            issues.append(QualityIssue(
                severity="error",
                code="missing_gestures",
                message=f"Calibration is missing gesture class(es): {missing_gestures}.",
                metric_value=float(len(missing_gestures)),
                threshold=0.0,
            ))
        present_counts = set(gesture_counts.values())
        if len(present_counts) > 1:
            issues.append(QualityIssue(
                severity="warning",
                code="unbalanced_repetitions",
                message=f"Uneven repetition counts across gestures (min={min(present_counts)}, max={max(present_counts)}).",
                metric_value=float(max(present_counts) - min(present_counts)),
                threshold=0.0,
            ))

    mean_cosine_margin: float | None = None
    separability_threshold: float | None = None
    if model is not None and valid_labels and len(gesture_counts) >= 2:
        min_reps = min(gesture_counts.values())
        separability_threshold = cfg.multi_shot_margin_min if min_reps >= 2 else cfg.one_shot_margin_min
        mean_cosine_margin = _embedding_cosine_margin(recs, y.astype(np.int64), model, sample_rate)
        if mean_cosine_margin is not None and mean_cosine_margin < separability_threshold:
            regime = "multi-shot" if min_reps >= 2 else "1-shot"
            issues.append(QualityIssue(
                severity="warning",
                code="low_embedding_separability",
                message=(
                    f"Mean adapted-embedding cosine margin is {mean_cosine_margin:.3f} "
                    f"(< {separability_threshold:.2f} advisory threshold for {regime} calibration)."
                ),
                metric_value=mean_cosine_margin,
                threshold=separability_threshold,
            ))

    return CalibrationQualityReport(
        status=_status_from_issues(issues),
        issues=issues,
        recording_reports=recording_reports,
        flagged_recordings=flagged_recordings,
        gesture_counts=gesture_counts,
        missing_gestures=missing_gestures,
        mean_cosine_margin=mean_cosine_margin,
        separability_threshold=separability_threshold,
    )
