"""MyoE encoder (v0.3.0 rms_wl32 default + legacy rms16 support), personalization, and CPU inference."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from fractions import Fraction
from importlib.resources import files
from pathlib import Path
from typing import Literal
import zipfile

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from torch import nn

from .numpy_runtime import (
    CHANNELS_TO_FEATURE_SET,
    DEFAULT_FEATURE_SET,
    FEATURE_SET_CHANNELS,
    _METADATA_FILENAME,
    _read_npz_archive,
    encoder_schema_for_channels,
    preprocess_window_numpy,
    sample_index as _sample_index,
    validate_feature_set,
    validate_metadata,
    window_bin_edges,
)

SOURCE_STATE_HASHES = {
    "rms_wl32": "e69200c093fe5e8c6deafeff482d5e7e110a2278f6cdd993b74edb8c1a8b9019",
    "rms16": "46efd84b1f06befb2e2c9ffa66dc37977cbb6d6a8e57e62d951ae99c88204178",
}
SOURCE_ARTIFACTS = {
    "rms_wl32": "data/source-rms_wl32-2101.npz",
    "rms16": "data/source-2101.npz",
}
SOURCE_STATE_HASH = SOURCE_STATE_HASHES["rms_wl32"]
LEGACY_RMS16_STATE_HASH = SOURCE_STATE_HASHES["rms16"]

PERSONALIZATION_CONFIGS = {
    "standard": {
        "personalization_mode": "standard",
        "adaptation_steps": 2000,
        "warmup_steps": 100,
        "schedule_total_steps": 2000,
        "schedule_type": "warmup_cosine",
        "peak_lr": 0.001,
        "min_lr": 0.00001,
    },
    "fast": {
        "personalization_mode": "fast",
        "adaptation_steps": 1000,
        "warmup_steps": 100,
        "schedule_total_steps": 2000,
        "schedule_type": "truncated_from_2000_cosine",
        "peak_lr": 0.001,
        "min_lr": 0.00001,
    },
}


class Encoder(nn.Module):
    def __init__(self, in_channels: int = 32):
        super().__init__()
        if in_channels not in CHANNELS_TO_FEATURE_SET:
            raise ValueError(f"Unsupported in_channels={in_channels}; expected 16 or 32")
        self.in_channels = int(in_channels)
        self.layers = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, 3, padding=1), nn.GroupNorm(8, 32, eps=1e-5), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.GroupNorm(8, 64, eps=1e-5), nn.ReLU())

    def forward(self, x):
        z = self.layers(x).mean(dim=2)
        norm = torch.linalg.vector_norm(z, dim=1, keepdim=True)
        return z / torch.where(norm > 0, norm, torch.ones_like(norm))


def _new_encoder(in_channels: int = 32):
    with torch.random.fork_rng(devices=[]):
        return Encoder(in_channels=in_channels)


def _model_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


class MyoEModel:
    """A source encoder with an optional calibration-only classifier head."""
    def __init__(self, encoder, weights=None, bias=None, metadata=None):
        self.encoder = encoder.cpu().eval()
        self.in_channels = int(self.encoder.layers[0].in_channels)
        self.feature_set = CHANNELS_TO_FEATURE_SET[self.in_channels]
        self.weights = weights
        self.bias = bias
        self.metadata = validate_metadata(metadata, in_channels=self.in_channels) if metadata is not None else None

    @property
    def personalization_mode(self):
        return None if self.metadata is None else self.metadata["personalization_mode"]

    def save(self, path):
        save_model(self, path)


def _from_payload(payload, metadata=None, in_channels: int | None = None):
    if in_channels is None:
        if "layers.0.weight" not in payload or payload["layers.0.weight"].ndim != 3:
            raise ValueError("Invalid encoder state array")
        in_channels = int(payload["layers.0.weight"].shape[1])
    model = _new_encoder(in_channels=in_channels)
    schema = model.state_dict()
    names = set(schema)
    if set(payload) not in (names, names | {"head.weights", "head.bias"}):
        raise ValueError("Invalid MyoE archive members")
    state = {}
    for name, template in schema.items():
        array = payload[name]
        if array.dtype != np.float32 or tuple(array.shape) != tuple(template.shape) or not np.isfinite(array).all():
            raise ValueError("Invalid encoder state array")
        state[name] = torch.from_numpy(array)
    model.load_state_dict(state, strict=True)
    weights, bias = payload.get("head.weights"), payload.get("head.bias")
    resolved_metadata = None
    if weights is not None:
        if weights.dtype != np.float64 or bias.dtype != np.float64 or weights.shape != (16, 64) or bias.shape != (16,):
            raise ValueError("Invalid classifier arrays")
        if not np.isfinite(weights).all() or not np.isfinite(bias).all():
            raise ValueError("Nonfinite classifier parameters")
        if metadata is not None:
            resolved_metadata = validate_metadata(metadata, in_channels=in_channels)
        else:
            resolved_metadata = {
                **PERSONALIZATION_CONFIGS["standard"],
                "feature_set": CHANNELS_TO_FEATURE_SET[in_channels],
                "encoder_in_channels": in_channels,
            }
    elif metadata is not None:
        raise ValueError("Metadata is only valid for models with a classifier head")
    return MyoEModel(model, weights, bias, metadata=resolved_metadata)


def load_pretrained(path=None, *, feature_set: Literal["rms_wl32", "rms16"] = DEFAULT_FEATURE_SET):
    """Load the 18-source seed-2101 encoder ('rms_wl32' default, or legacy 'rms16')."""
    validate_feature_set(feature_set)
    path = files("myoe").joinpath(SOURCE_ARTIFACTS[feature_set]) if path is None else path
    payload, metadata, in_channels = _read_npz_archive(path)
    model = _from_payload(payload, metadata=metadata, in_channels=in_channels)
    expected_hash = SOURCE_STATE_HASHES[feature_set]
    if _model_hash(model.encoder) != expected_hash or model.weights is not None:
        raise ValueError("Pretrained encoder identity does not match the verified source")
    return model


load_pretrained_encoder = load_pretrained


def save_model(model, path):
    if not isinstance(model, MyoEModel):
        raise TypeError("Expected a MyoEModel")
    arrays = {name: value.detach().cpu().numpy().copy() for name, value in model.encoder.state_dict().items()}
    if model.weights is not None:
        arrays.update({"head.weights": model.weights, "head.bias": model.bias})
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    if model.weights is not None and model.metadata is not None:
        meta = validate_metadata(model.metadata, in_channels=model.in_channels)
        with zipfile.ZipFile(buffer, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(_METADATA_FILENAME, json.dumps(meta, sort_keys=True).encode("utf-8"))
    if hasattr(path, "write"):
        path.write(buffer.getvalue())
    else:
        Path(path).write_bytes(buffer.getvalue())


def load_model(path):
    """Load a schema-validated, non-pickle MyoE numeric archive (v0.1.0, v0.2.0, or v0.3.0)."""
    payload, metadata, in_channels = _read_npz_archive(path)
    return _from_payload(payload, metadata=metadata, in_channels=in_channels)


def preprocess(samples, sample_rate=2048, *, feature_set: Literal["rms_wl32", "rms16"] = DEFAULT_FEATURE_SET):
    """Transform one 5-second, 16-channel physical-mV trial into 39 windows of shape (C_in, 20)."""
    validate_feature_set(feature_set)
    if sample_rate != 2048:
        raise ValueError("Expected 2048 Hz samples")
    x = np.asarray(samples, dtype=np.float64)
    if x.shape != (10240, 16) or not np.isfinite(x).all():
        raise ValueError("Expected finite (10240, 16) physical-mV samples")
    c_in = FEATURE_SET_CHANNELS[feature_set]
    result = np.empty((39, c_in, 20), dtype=np.float32)
    for k in range(39):
        edges = window_bin_edges(k, start_offset=Fraction(1, 2))
        result[k] = preprocess_window_numpy(x, edges, feature_set=feature_set)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed windows")
    return result


def _windows(windows, expected_channels: int):
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (expected_channels, 20) or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite windows with shape (N,{expected_channels},20)")
    return np.ascontiguousarray(x)


def _calibration(windows, labels, expected_channels: int):
    x = _windows(windows, expected_channels)
    y = np.asarray(labels)
    if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or set(y.tolist()) != set(range(1, 17)):
        raise ValueError("Calibration must contain integer gesture labels 1 through 16")
    if len(x) != 624 or any(np.count_nonzero(y == gesture) != 39 for gesture in range(1, 17)):
        raise ValueError("Provide exactly 39 windows from one trial per gesture")
    return x, y.astype(np.int64)


def _features(encoder, x):
    encoder.eval()
    with torch.inference_mode():
        return np.concatenate([encoder(torch.from_numpy(part.copy())).numpy().astype(np.float64)
                               for part in np.array_split(x, max(1, math.ceil(len(x) / 1024)))])


def fit_head(model, windows, labels):
    """Fit only the original calibration classifier on a frozen encoder."""
    x, y = _calibration(windows, labels, model.in_channels)
    with threadpool_limits(limits=1):
        features = _features(model.encoder, x)
    counts = np.bincount(y, minlength=17)
    masses = np.asarray([1 / (16 * counts[g]) for g in y], dtype=np.float64)
    def objective(parameters):
        w, b = parameters[:1024].reshape(16, 64), parameters[1024:]
        logits = features @ w.T + b
        lp = logits - logsumexp(logits, axis=1, keepdims=True)
        value = .001 / 2 * (np.sum(w*w) + np.sum(b*b)) - np.dot(masses, lp[np.arange(len(y)), y-1])
        residual = np.exp(lp)
        residual[np.arange(len(y)), y-1] -= 1
        residual *= masses[:, None]
        gradient = np.concatenate(((.001*w + residual.T @ features).ravel(), .001*b + residual.sum(axis=0)))
        return float(value), gradient
    with threadpool_limits(limits=1):
        result = minimize(objective, np.zeros(1040, dtype=np.float64), jac=True, method="L-BFGS-B",
                          options={"maxiter": 1000, "maxfun": 20000, "maxls": 50, "maxcor": 20,
                                   "gtol": 1e-8, "ftol": 1e-15})
        _, gradient = objective(result.x)
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or not np.isfinite(gradient).all() or np.max(np.abs(gradient)) > 1e-6:
        raise RuntimeError("Calibration head failed the numerical convergence check")
    return MyoEModel(copy.deepcopy(model.encoder), result.x[:1024].reshape(16, 64).copy(), result.x[1024:].copy())


def _learning_rate(step):
    return .001 * step / 100 if step <= 100 else .00001 + (.001 - .00001) / 2 * (1 + math.cos(math.pi * (step-100) / 1900))


def _stream_seed(seed, participant, draw):
    key = f"P0-FC2-stream-v1|{seed}|target-sampling|{participant:02d}|{draw}"
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")


def _sample_batch_indices(y, total_steps, seed, participant, draw):
    """Pre-generate the exact seeded (total_steps, 128) calibration batch index matrix."""
    rng = np.random.default_rng(_stream_seed(seed, participant, draw))
    rng_integers = rng.integers
    pools = [np.flatnonzero(y == gesture) for gesture in range(1, 17)]
    pool_lens = [len(pool) for pool in pools]
    indices = np.empty((total_steps, 128), dtype=np.int64)
    for step_idx in range(total_steps):
        row = indices[step_idx]
        for b in range(128):
            gesture_idx = int(rng_integers(1, 17)) - 1
            row[b] = pools[gesture_idx][int(rng_integers(pool_lens[gesture_idx]))]
    return torch.from_numpy(indices)


def _all_finite_tensors(tensors):
    """Check finiteness across a parameter/gradient sequence via a single fused L_inf norm."""
    return bool(torch.isfinite(torch.stack(torch._foreach_norm(tensors, ord=float("inf")))).all())


def personalize(model, windows, labels, mode: Literal["standard", "fast"] = "standard", *,
                seed=2101, participant=1, draw=1, progress=None, num_threads: int = 1):
    """Run full-encoder updates ('standard': 2,000; 'fast': 1,000) and refit a head."""
    if not isinstance(mode, str) or mode not in PERSONALIZATION_CONFIGS:
        raise ValueError(f"Unknown personalization mode {mode!r}; expected 'standard' or 'fast'")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError("num_threads must be a positive integer")
    config = PERSONALIZATION_CONFIGS[mode]
    total_steps = config["adaptation_steps"]
    x, y = _calibration(windows, labels, model.in_channels)
    if not isinstance(seed, int) or not isinstance(participant, int) or not isinstance(draw, int) or participant < 1 or draw < 0:
        raise ValueError("seed, participant and draw must be integer stream coordinates")
    expected_hash = SOURCE_STATE_HASHES.get(model.feature_set)
    if model.weights is not None or _model_hash(model.encoder) != expected_hash:
        raise ValueError("Personalization must start from the verified source encoder")
    encoder = copy.deepcopy(model.encoder).train()
    # Isolate initialization from the caller's RNG even though these parameters are reset.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Linear(64, 16)
    with torch.no_grad():
        head.weight.zero_(); head.bias.zero_()
    enc_params = tuple(encoder.parameters())
    head_params = tuple(head.parameters())
    all_params = enc_params + head_params
    optimizer = torch.optim.Adam(all_params, lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0, foreach=True)
    param_group = optimizer.param_groups[0]
    x_tensor = torch.from_numpy(x)
    y_tensor = torch.from_numpy(y - 1)
    batch_indices = _sample_batch_indices(y, total_steps, seed, participant, draw)
    prev_threads = torch.get_num_threads()
    try:
        if prev_threads != num_threads:
            torch.set_num_threads(num_threads)
        with threadpool_limits(limits=num_threads):
            for step in range(1, total_steps + 1):
                selected = batch_indices[step - 1]
                param_group["lr"] = _learning_rate(step)
                optimizer.zero_grad(set_to_none=True)
                logits = head(encoder(x_tensor.index_select(0, selected)))
                loss = (torch.nn.functional.cross_entropy(logits, y_tensor.index_select(0, selected))
                        + .0001 / 2 * sum(torch.sum(p * p) for p in enc_params)
                        + .001 / 2 * sum(torch.sum(p * p) for p in head_params))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                grads = [p.grad for p in all_params]
                if any(g is None for g in grads) or not _all_finite_tensors(grads):
                    raise RuntimeError("Nonfinite training gradient")
                optimizer.step()
                if not _all_finite_tensors(all_params):
                    raise RuntimeError("Nonfinite training update")
                if progress is not None:
                    progress(step, total_steps)
    finally:
        if torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)
    fitted = fit_head(MyoEModel(encoder), x, y)
    fitted.metadata = {
        **config,
        "feature_set": model.feature_set,
        "encoder_in_channels": model.in_channels,
    }
    return fitted


def predict_windows(model, windows):
    if model.weights is None or model.bias is None:
        raise ValueError("Fit a calibration head or personalize before prediction")
    x = _windows(windows, model.in_channels)
    logits = _features(model.encoder, x) @ model.weights.T + model.bias
    probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return {"labels": logits.argmax(axis=1) + 1, "probabilities": probabilities}


def predict_recording(model, samples, sample_rate=2048):
    return predict_windows(model, preprocess(samples, sample_rate=sample_rate, feature_set=model.feature_set))
