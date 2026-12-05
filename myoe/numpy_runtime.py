"""Zero-PyTorch pure-NumPy inference runtime for MyoE personalized models."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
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

_METADATA_FILENAME = "metadata.json"
_METADATA_MAX_BYTES = 4096
_METADATA_KEYS = frozenset({
    "personalization_mode",
    "adaptation_steps",
    "warmup_steps",
    "schedule_total_steps",
    "schedule_type",
    "peak_lr",
    "min_lr",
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
_ENCODER_SCHEMA = {
    "layers.0.weight": ((32, 16, 3), np.dtype("float32")),
    "layers.0.bias": ((32,), np.dtype("float32")),
    "layers.1.weight": ((32,), np.dtype("float32")),
    "layers.1.bias": ((32,), np.dtype("float32")),
    "layers.3.weight": ((64, 32, 3), np.dtype("float32")),
    "layers.3.bias": ((64,), np.dtype("float32")),
    "layers.4.weight": ((64,), np.dtype("float32")),
    "layers.4.bias": ((64,), np.dtype("float32")),
}
_HEAD_SCHEMA = {
    "head.weights": ((16, 64), np.dtype("float64")),
    "head.bias": ((16,), np.dtype("float64")),
}


def sample_index(t: Fraction) -> int:
    """Exact half-up sample index at 2048 Hz matching myoe.core._sample_index."""
    value = SAMPLE_RATE * t + Fraction(1, 2)
    return value.numerator // value.denominator


def window_bin_edges(hop_index: int, start_offset: Fraction = Fraction(0)) -> list[int]:
    """Return the exact 21 sample-index bin edges for a given hop index."""
    base = start_offset + hop_index * HOP_DURATION
    return [sample_index(base + j * BIN_DURATION) for j in range(WINDOW_BINS + 1)]


def preprocess_window_numpy(window_samples: np.ndarray, bin_edges: list[int]) -> np.ndarray:
    """Transform one raw physical-mV window (L, 16) with exact local bin edges into (16, 20) float32."""
    x = np.asarray(window_samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != NUM_CHANNELS or not np.isfinite(x).all():
        raise ValueError("Expected finite (L, 16) physical-mV window samples")
    if len(bin_edges) != WINDOW_BINS + 1 or bin_edges[0] < 0 or bin_edges[-1] > len(x):
        raise ValueError("Invalid bin edges for window length")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            energy = np.stack(
                [np.sqrt(np.mean(x[a:b] ** 2, axis=0, dtype=np.float64))
                 for a, b in zip(bin_edges[:-1], bin_edges[1:])],
                axis=1,
            )
            q = np.sqrt(np.mean(energy ** 2, dtype=np.float64))
            result = (np.log1p(energy / q) if q > 0 else np.zeros_like(energy)).astype(np.float32)
        except FloatingPointError as exc:
            raise ValueError("Signal magnitude overflows preprocessing") from exc
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed window")
    return result


def preprocess_recording_numpy(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Pure-NumPy equivalent of myoe.preprocess for one (10240, 16) or (16, 10240) trial."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError("Expected 2048 Hz samples")
    x = np.asarray(samples, dtype=np.float64)
    if x.shape == (NUM_CHANNELS, RECORDING_SAMPLES):
        x = x.T
    if x.shape != (RECORDING_SAMPLES, NUM_CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Expected finite (10240, 16) physical-mV samples")
    result = np.empty((39, NUM_CHANNELS, WINDOW_BINS), dtype=np.float32)
    for k in range(39):
        edges = window_bin_edges(k, start_offset=CROP_START_SEC)
        result[k] = preprocess_window_numpy(x, edges)
    return result


def _validate_metadata(raw) -> dict:
    if not isinstance(raw, dict) or set(raw) != _METADATA_KEYS:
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
    return {
        "personalization_mode": mode,
        "adaptation_steps": steps,
        "warmup_steps": warmup,
        "schedule_total_steps": schedule_total,
        "schedule_type": schedule_type,
        "peak_lr": float(peak_lr),
        "min_lr": float(min_lr),
    }


def _read_npz_archive(path):
    """Schema-validated, non-pickle archive reader matching myoe.core._read_payload."""
    if hasattr(path, "read"):
        blob = path.read(2_000_001)
    else:
        with open(path, "rb") as stream:
            blob = stream.read(2_000_001)
    if len(blob) > 2_000_000:
        raise ValueError("Model archive exceeds 2 MB")
    try:
        metadata = None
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
            if set(names) not in (set(_ENCODER_SCHEMA), set(_ENCODER_SCHEMA) | set(_HEAD_SCHEMA)):
                raise ValueError("Invalid model archive members")
            if meta_items and set(names) != (set(_ENCODER_SCHEMA) | set(_HEAD_SCHEMA)):
                raise ValueError("Metadata is only valid for archives with a classifier head")
            schema = dict(_ENCODER_SCHEMA)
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
                metadata = _validate_metadata(json.loads(raw_meta.decode("utf-8")))
        with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
            payload = {name: arrays[name].copy() for name in arrays.files if name != _METADATA_FILENAME}
    except Exception as exc:
        raise ValueError("Invalid MyoE numeric archive") from exc
    return payload, metadata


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
    """Pure-NumPy MyoE inference model with zero PyTorch dependency."""

    def __init__(
        self,
        encoder_state: dict[str, np.ndarray],
        weights: np.ndarray | None = None,
        bias: np.ndarray | None = None,
        metadata: dict | None = None,
    ):
        for name, (expected_shape, expected_dtype) in _ENCODER_SCHEMA.items():
            if name not in encoder_state:
                raise ValueError(f"Missing encoder parameter: {name}")
            arr = np.asarray(encoder_state[name])
            if arr.dtype != expected_dtype or tuple(arr.shape) != expected_shape or not np.isfinite(arr).all():
                raise ValueError(f"Invalid encoder state array: {name}")
        self.encoder_state = {name: np.ascontiguousarray(encoder_state[name], dtype=np.float32) for name in _ENCODER_SCHEMA}
        # Pre-flatten Conv1d weights to (C_out, 3 * C_in) matching [t-1, t, t+1] column concatenation.
        self._w0 = np.ascontiguousarray(np.transpose(self.encoder_state["layers.0.weight"], (0, 2, 1)).reshape(32, 48))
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

        self.metadata = _validate_metadata(metadata) if metadata is not None else None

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
        """Compute L2-normalized 64-D embeddings (float64) for (N, 16, 20) windows."""
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim == 2 and x.shape == (NUM_CHANNELS, WINDOW_BINS):
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (NUM_CHANNELS, WINDOW_BINS) or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Expected finite windows with shape (N, 16, 20)")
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
        return self.predict_windows(preprocess_recording_numpy(samples, sample_rate=sample_rate))


def load_numpy_model(path: str | Path | io.BytesIO) -> NumPyMyoEModel:
    """Load a schema-validated MyoE .npz archive into a zero-PyTorch NumPyMyoEModel."""
    payload, metadata = _read_npz_archive(path)
    encoder_state = {name: payload[name] for name in _ENCODER_SCHEMA}
    weights = payload.get("head.weights")
    bias = payload.get("head.bias")
    resolved_metadata = None
    if weights is not None:
        resolved_metadata = _validate_metadata(metadata) if metadata is not None else dict(_DEFAULT_STANDARD_METADATA)
    return NumPyMyoEModel(encoder_state, weights=weights, bias=bias, metadata=resolved_metadata)
