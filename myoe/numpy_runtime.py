"""Zero-PyTorch pure-NumPy inference runtime for MyoE personalized models."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Literal
import zipfile

import numpy as np

SAMPLE_RATE = 2048
NUM_CHANNELS = 16
RECORDING_SAMPLES = 5 * SAMPLE_RATE  # 10240
WINDOW_BINS = 20
WINDOW_DURATION = Fraction(2, 10)    # 200 ms
HOP_DURATION = Fraction(1, 10)       # 100 ms
BIN_DURATION = Fraction(1, 100)      # 10 ms
CROP_START_SEC = Fraction(1, 2)      # 0.5 s

DEFAULT_FEATURE_SET = "rms_wl32"
FEATURE_SET_CHANNELS = {
    "rms_wl32": 32,
    "rms16": 16,
}
CHANNELS_TO_FEATURE_SET = {32: "rms_wl32", 16: "rms16"}

_METADATA_FILENAME = "metadata.json"
_METADATA_MAX_BYTES = 4096
_LEGACY_METADATA_KEYS = frozenset({
    "personalization_mode",
    "adaptation_steps",
    "warmup_steps",
    "schedule_total_steps",
    "schedule_type",
    "peak_lr",
    "min_lr",
})
_V03_METADATA_KEYS = _LEGACY_METADATA_KEYS | frozenset({
    "feature_set",
    "encoder_in_channels",
})
_DEFAULT_STANDARD_METADATA = {
    "personalization_mode": "standard",
    "adaptation_steps": 2000,
    "warmup_steps": 100,
    "schedule_total_steps": 2000,
    "schedule_type": "warmup_cosine",
    "peak_lr": 0.001,
    "min_lr": 0.00001,
}
_HEAD_SCHEMA = {
    "head.weights": ((16, 64), np.dtype("float64")),
    "head.bias": ((16,), np.dtype("float64")),
}


def encoder_schema_for_channels(in_channels: int) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    if in_channels not in CHANNELS_TO_FEATURE_SET:
        raise ValueError(f"Unsupported encoder_in_channels={in_channels}; expected 16 or 32")
    return {
        "layers.0.weight": ((32, in_channels, 3), np.dtype("float32")),
        "layers.0.bias": ((32,), np.dtype("float32")),
        "layers.1.weight": ((32,), np.dtype("float32")),
        "layers.1.bias": ((32,), np.dtype("float32")),
        "layers.3.weight": ((64, 32, 3), np.dtype("float32")),
        "layers.3.bias": ((64,), np.dtype("float32")),
        "layers.4.weight": ((64,), np.dtype("float32")),
        "layers.4.bias": ((64,), np.dtype("float32")),
    }


def validate_feature_set(feature_set: str) -> str:
    if not isinstance(feature_set, str) or feature_set not in FEATURE_SET_CHANNELS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; expected 'rms_wl32' or 'rms16'")
    return feature_set


def sample_index(t: Fraction) -> int:
    """Exact half-up sample index at 2048 Hz matching myoe.core._sample_index."""
    value = SAMPLE_RATE * t + Fraction(1, 2)
    return value.numerator // value.denominator


def window_bin_edges(hop_index: int, start_offset: Fraction = Fraction(0)) -> list[int]:
    """Return the exact 21 sample-index bin edges for a given hop index."""
    base = start_offset + hop_index * HOP_DURATION
    return [sample_index(base + j * BIN_DURATION) for j in range(WINDOW_BINS + 1)]


def preprocess_window_numpy(
    window_samples: np.ndarray,
    bin_edges: list[int],
    *,
    feature_set: Literal["rms_wl32", "rms16"] = DEFAULT_FEATURE_SET,
) -> np.ndarray:
    """Transform one raw physical-mV window (L, 16) with exact local bin edges into (C_in, 20) float32."""
    validate_feature_set(feature_set)
    x = np.asarray(window_samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != NUM_CHANNELS or not np.isfinite(x).all():
        raise ValueError("Expected finite (L, 16) physical-mV window samples")
    if len(bin_edges) != WINDOW_BINS + 1 or bin_edges[0] < 0 or bin_edges[-1] > len(x):
        raise ValueError("Invalid bin edges for window length")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            segs = [x[a:b] for a, b in zip(bin_edges[:-1], bin_edges[1:])]
            rms_bins = np.stack(
                [np.sqrt(np.mean(seg * seg, axis=0, dtype=np.float64)) for seg in segs],
                axis=1,
            )
            q_rms = float(np.sqrt(np.mean(rms_bins * rms_bins, dtype=np.float64)))
            f_rms = np.log1p(rms_bins / q_rms) if q_rms > 0.0 else np.zeros_like(rms_bins)
            if feature_set == "rms16":
                result = f_rms.astype(np.float32)
            else:
                wl_bins = np.stack(
                    [np.mean(np.abs(seg[1:] - seg[:-1]), axis=0, dtype=np.float64) for seg in segs],
                    axis=1,
                )
                q_wl = float(np.sqrt(np.mean(wl_bins * wl_bins, dtype=np.float64)))
                f_wl = np.log1p(wl_bins / q_wl) if q_wl > 0.0 else np.zeros_like(wl_bins)
                result = np.concatenate((f_rms, f_wl), axis=0).astype(np.float32)
        except FloatingPointError as exc:
            raise ValueError("Signal magnitude overflows preprocessing") from exc
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed window")
    return result


def preprocess_recording_numpy(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    feature_set: Literal["rms_wl32", "rms16"] = DEFAULT_FEATURE_SET,
) -> np.ndarray:
    """Pure-NumPy equivalent of myoe.preprocess for one (10240, 16) or (16, 10240) trial."""
    validate_feature_set(feature_set)
    if sample_rate != SAMPLE_RATE:
        raise ValueError("Expected 2048 Hz samples")
    x = np.asarray(samples, dtype=np.float64)
    if x.shape == (NUM_CHANNELS, RECORDING_SAMPLES):
        x = x.T
    if x.shape != (RECORDING_SAMPLES, NUM_CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Expected finite (10240, 16) physical-mV samples")
    c_in = FEATURE_SET_CHANNELS[feature_set]
    result = np.empty((39, c_in, WINDOW_BINS), dtype=np.float32)
    for k in range(39):
        edges = window_bin_edges(k, start_offset=CROP_START_SEC)
        result[k] = preprocess_window_numpy(x, edges, feature_set=feature_set)
    return result


def validate_metadata(raw, *, in_channels: int) -> dict:
    """Validate v0.2.0 or v0.3.0 personalization metadata and check channel consistency."""
    if not isinstance(raw, dict) or set(raw) not in (_LEGACY_METADATA_KEYS, _V03_METADATA_KEYS):
        raise ValueError("Invalid personalization metadata fields")
    mode = raw["personalization_mode"]
    if not isinstance(mode, str) or mode not in ("standard", "fast"):
        raise ValueError("Invalid personalization mode in metadata")
    steps = raw["adaptation_steps"]
    warmup = raw["warmup_steps"]
    schedule_total = raw["schedule_total_steps"]
    if (isinstance(steps, bool) or not isinstance(steps, int) or
            isinstance(warmup, bool) or not isinstance(warmup, int) or
            isinstance(schedule_total, bool) or not isinstance(schedule_total, int) or
            steps <= 0 or warmup < 0 or schedule_total <= 0 or steps > schedule_total):
        raise ValueError("Invalid schedule step counts in metadata")
    schedule_type = raw["schedule_type"]
    if not isinstance(schedule_type, str) or not schedule_type:
        raise ValueError("Invalid schedule_type in metadata")
    peak_lr = raw["peak_lr"]
    min_lr = raw["min_lr"]
    if (isinstance(peak_lr, bool) or not isinstance(peak_lr, (int, float)) or
            isinstance(min_lr, bool) or not isinstance(min_lr, (int, float)) or
            not math.isfinite(peak_lr) or not math.isfinite(min_lr) or
            peak_lr <= 0 or min_lr <= 0 or min_lr > peak_lr):
        raise ValueError("Invalid learning-rate bounds in metadata")

    expected_fs = CHANNELS_TO_FEATURE_SET[in_channels]
    if "feature_set" in raw:
        fs = validate_feature_set(raw["feature_set"])
        meta_ch = raw["encoder_in_channels"]
        if isinstance(meta_ch, bool) or not isinstance(meta_ch, int) or meta_ch != in_channels:
            raise ValueError("Metadata encoder_in_channels does not match encoder weights")
        if FEATURE_SET_CHANNELS[fs] != in_channels:
            raise ValueError("Metadata feature_set does not match encoder weights")
    else:
        fs = expected_fs

    return {
        "personalization_mode": mode,
        "adaptation_steps": steps,
        "warmup_steps": warmup,
        "schedule_total_steps": schedule_total,
        "schedule_type": schedule_type,
        "peak_lr": float(peak_lr),
        "min_lr": float(min_lr),
        "feature_set": fs,
        "encoder_in_channels": in_channels,
    }


def _read_npz_archive(path):
    """Schema-validated, non-pickle archive reader supporting 32-ch (v0.3.0) and 16-ch (legacy)."""
    if hasattr(path, "read"):
        blob = path.read(2_000_001)
    else:
        with open(path, "rb") as stream:
            blob = stream.read(2_000_001)
    if len(blob) > 2_000_000:
        raise ValueError("Model archive exceeds 2 MB")
    try:
        metadata = None
        in_channels = None
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            info = archive.infolist()
            filenames = [item.filename for item in info]
            if len(filenames) != len(set(filenames)) or sum(item.file_size for item in info) > 2_000_000:
                raise ValueError("Invalid model archive members")
            npy_items = [item for item in info if item.filename.endswith(".npy")]
            meta_items = [item for item in info if item.filename == _METADATA_FILENAME]
            if len(npy_items) + len(meta_items) != len(info):
                raise ValueError("Invalid model archive members")
            names = [item.filename[:-4] for item in npy_items]
            enc_names = set(encoder_schema_for_channels(32))
            if set(names) not in (enc_names, enc_names | set(_HEAD_SCHEMA)):
                raise ValueError("Invalid model archive members")
            if meta_items and set(names) != (enc_names | set(_HEAD_SCHEMA)):
                raise ValueError("Metadata is only valid for archives with a classifier head")

            # Inspect layers.0.weight header first to determine in_channels (16 or 32)
            conv0_item = next(item for item in npy_items if item.filename == "layers.0.weight.npy")
            if conv0_item.compress_size > 2_000_000 or conv0_item.file_size > 2_000_000:
                raise ValueError("Model archive member exceeds limit")
            with archive.open(conv0_item) as member:
                if np.lib.format.read_magic(member) != (1, 0):
                    raise ValueError("Unsupported numeric-array format")
                shape0, fortran0, dtype0 = np.lib.format.read_array_header_1_0(member)
                if (fortran0 or dtype0 != np.dtype("float32") or len(shape0) != 3 or
                        shape0[0] != 32 or shape0[2] != 3 or shape0[1] not in CHANNELS_TO_FEATURE_SET):
                    raise ValueError("Invalid conv1 numeric-array header")
                in_channels = int(shape0[1])

            schema = encoder_schema_for_channels(in_channels)
            schema.update(_HEAD_SCHEMA)
            for item in npy_items:
                if item.compress_size > 2_000_000 or item.file_size > 2_000_000:
                    raise ValueError("Model archive member exceeds limit")
                with archive.open(item) as member:
                    version = np.lib.format.read_magic(member)
                    if version != (1, 0):
                        raise ValueError("Unsupported numeric-array format")
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
                    expected_shape, expected_dtype = schema[item.filename[:-4]]
                    if (shape != expected_shape or dtype != expected_dtype or fortran or
                            item.file_size - member.tell() != math.prod(shape) * dtype.itemsize):
                        raise ValueError("Invalid numeric-array header")
            if meta_items:
                meta_item = meta_items[0]
                if meta_item.compress_size > _METADATA_MAX_BYTES or meta_item.file_size > _METADATA_MAX_BYTES:
                    raise ValueError("Model metadata exceeds size limit")
                with archive.open(meta_item) as member:
                    raw_meta = member.read(_METADATA_MAX_BYTES + 1)
                if len(raw_meta) > _METADATA_MAX_BYTES:
                    raise ValueError("Model metadata exceeds size limit")
                metadata = validate_metadata(json.loads(raw_meta.decode("utf-8")), in_channels=in_channels)
        with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
            payload = {name: arrays[name].copy() for name in arrays.files if name != _METADATA_FILENAME}
    except Exception as exc:
        raise ValueError("Invalid MyoE numeric archive") from exc
    return payload, metadata, in_channels


def _conv1d_k3_p1(x: np.ndarray, w_flat: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact float32 Conv1d(k=3, padding=1) using pre-flattened (C_out, 3 * C_in) weights."""
    n, c_in, t = x.shape
    xp = np.zeros((n, c_in, t + 2), dtype=np.float32)
    xp[:, :, 1:-1] = x
    cols = np.concatenate((xp[:, :, :-2], xp[:, :, 1:-1], xp[:, :, 2:]), axis=1)
    if n == 1:
        return (w_flat @ cols[0] + bias[:, None])[None]
    return np.matmul(w_flat, cols) + bias[None, :, None]


def _group_norm_8(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact float32 GroupNorm(num_groups=8, eps=1e-5)."""
    n, c, t = x.shape
    xg = x.reshape(n, 8, c // 8, t)
    mean = xg.mean(axis=(2, 3), keepdims=True)
    diff = xg - mean
    var = np.mean(diff * diff, axis=(2, 3), keepdims=True)
    normed = diff / np.sqrt(var + np.float32(1e-5))
    return normed.reshape(n, c, t) * weight[None, :, None] + bias[None, :, None]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class NumPyMyoEModel:
    """Pure-NumPy MyoE inference model supporting 32-ch (rms_wl32) and legacy 16-ch (rms16)."""

    def __init__(
        self,
        encoder_state: dict[str, np.ndarray],
        weights: np.ndarray | None = None,
        bias: np.ndarray | None = None,
        metadata: dict | None = None,
    ):
        if "layers.0.weight" not in encoder_state:
            raise ValueError("Missing encoder parameter: layers.0.weight")
        w0_arr = np.asarray(encoder_state["layers.0.weight"])
        if w0_arr.ndim != 3 or w0_arr.shape[1] not in CHANNELS_TO_FEATURE_SET:
            raise ValueError("Invalid layers.0.weight shape")
        self.in_channels = int(w0_arr.shape[1])
        self.feature_set = CHANNELS_TO_FEATURE_SET[self.in_channels]
        schema = encoder_schema_for_channels(self.in_channels)

        for name, (expected_shape, expected_dtype) in schema.items():
            if name not in encoder_state:
                raise ValueError(f"Missing encoder parameter: {name}")
            arr = np.asarray(encoder_state[name])
            if arr.dtype != expected_dtype or tuple(arr.shape) != expected_shape or not np.isfinite(arr).all():
                raise ValueError(f"Invalid encoder state array: {name}")
        self.encoder_state = {name: np.ascontiguousarray(encoder_state[name], dtype=np.float32) for name in schema}
        self._w0 = np.ascontiguousarray(
            np.transpose(self.encoder_state["layers.0.weight"], (0, 2, 1)).reshape(32, 3 * self.in_channels)
        )
        self._b0 = self.encoder_state["layers.0.bias"]
        self._gn0_w = self.encoder_state["layers.1.weight"]
        self._gn0_b = self.encoder_state["layers.1.bias"]
        self._w1 = np.ascontiguousarray(np.transpose(self.encoder_state["layers.3.weight"], (0, 2, 1)).reshape(64, 96))
        self._b1 = self.encoder_state["layers.3.bias"]
        self._gn1_w = self.encoder_state["layers.4.weight"]
        self._gn1_b = self.encoder_state["layers.4.bias"]

        if weights is not None or bias is not None:
            if weights is None or bias is None:
                raise ValueError("Both classifier weights and bias are required")
            w = np.asarray(weights)
            b = np.asarray(bias)
            if w.dtype != np.float64 or b.dtype != np.float64 or w.shape != (16, 64) or b.shape != (16,):
                raise ValueError("Invalid classifier arrays")
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite classifier parameters")
            self.weights: np.ndarray | None = np.ascontiguousarray(w, dtype=np.float64)
            self.bias: np.ndarray | None = np.ascontiguousarray(b, dtype=np.float64)
            self._weights_t: np.ndarray | None = np.ascontiguousarray(self.weights.T, dtype=np.float64)
        else:
            self.weights = None
            self.bias = None
            self._weights_t = None

        self.metadata = validate_metadata(metadata, in_channels=self.in_channels) if metadata is not None else None

    @property
    def personalization_mode(self) -> str | None:
        return None if self.metadata is None else self.metadata["personalization_mode"]

    def encoder_hash(self) -> str:
        """Compute the exact same SHA-256 encoder state digest as myoe.core._model_hash."""
        h = hashlib.sha256()
        for name, arr in sorted(self.encoder_state.items()):
            value = np.ascontiguousarray(arr)
            h.update(name.encode())
            h.update(b"torch.float32")
            h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            h.update(value.tobytes())
        return h.hexdigest()

    def encode(self, windows: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 64-D embeddings (float64) for (N, C_in, 20) windows."""
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim == 2 and x.shape == (self.in_channels, WINDOW_BINS):
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (self.in_channels, WINDOW_BINS) or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError(f"Expected finite windows with shape (N, {self.in_channels}, {WINDOW_BINS})")
        h = _conv1d_k3_p1(x, self._w0, self._b0)
        h = _group_norm_8(h, self._gn0_w, self._gn0_b)
        np.maximum(h, np.float32(0.0), out=h)
        h = _conv1d_k3_p1(h, self._w1, self._b1)
        h = _group_norm_8(h, self._gn1_w, self._gn1_b)
        np.maximum(h, np.float32(0.0), out=h)
        z = h.mean(axis=2)
        norm = np.linalg.norm(z, axis=1, keepdims=True)
        emb = z / np.where(norm > 0, norm, np.ones_like(norm))
        return emb.astype(np.float64)

    def logits_from_windows(self, windows: np.ndarray) -> np.ndarray:
        if self._weights_t is None or self.bias is None:
            raise ValueError("Fit a calibration head or personalize before prediction")
        return self.encode(windows) @ self._weights_t + self.bias

    def predict_windows(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        logits = self.logits_from_windows(windows)
        probs = _softmax(logits)
        return {"labels": logits.argmax(axis=1) + 1, "probabilities": probs}

    def predict_recording(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
        return self.predict_windows(
            preprocess_recording_numpy(samples, sample_rate=sample_rate, feature_set=self.feature_set)
        )


def load_numpy_model(path: str | Path | io.BytesIO) -> NumPyMyoEModel:
    """Load a schema-validated MyoE .npz archive (v0.1.0, v0.2.0, or v0.3.0) with zero PyTorch."""
    payload, metadata, in_channels = _read_npz_archive(path)
    schema = encoder_schema_for_channels(in_channels)
    encoder_state = {name: payload[name] for name in schema}
    weights = payload.get("head.weights")
    bias = payload.get("head.bias")
    resolved_metadata = None
    if weights is not None:
        if metadata is not None:
            resolved_metadata = validate_metadata(metadata, in_channels=in_channels)
        else:
            resolved_metadata = {
                **_DEFAULT_STANDARD_METADATA,
                "feature_set": CHANNELS_TO_FEATURE_SET[in_channels],
                "encoder_in_channels": in_channels,
            }
    return NumPyMyoEModel(encoder_state, weights=weights, bias=bias, metadata=resolved_metadata)
