"""Original E encoder, personalization, and CPU inference."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
import math
from fractions import Fraction
from importlib.resources import files
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from torch import nn

SOURCE_STATE_HASH = "46efd84b1f06befb2e2c9ffa66dc37977cbb6d6a8e57e62d951ae99c88204178"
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
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(16, 32, 3, padding=1), nn.GroupNorm(8, 32, eps=1e-5), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.GroupNorm(8, 64, eps=1e-5), nn.ReLU())

    def forward(self, x):
        z = self.layers(x).mean(dim=2)
        norm = torch.linalg.vector_norm(z, dim=1, keepdim=True)
        return z / torch.where(norm > 0, norm, torch.ones_like(norm))


def _new_encoder():
    with torch.random.fork_rng(devices=[]):
        return Encoder()


def _model_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def _validate_metadata(raw):
    if not isinstance(raw, dict) or set(raw) != _METADATA_KEYS:
        raise ValueError("Invalid personalization metadata fields")
    mode = raw["personalization_mode"]
    if not isinstance(mode, str) or mode not in PERSONALIZATION_CONFIGS:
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


class MyoEModel:
    """A source encoder with an optional calibration-only classifier head."""
    def __init__(self, encoder, weights=None, bias=None, metadata=None):
        self.encoder = encoder.cpu().eval()
        self.weights = weights
        self.bias = bias
        self.metadata = _validate_metadata(metadata) if metadata is not None else None

    @property
    def personalization_mode(self):
        return None if self.metadata is None else self.metadata["personalization_mode"]

    def save(self, path):
        save_model(self, path)


def _read_payload(path):
    """Read the bounded numeric archive without enabling pickle."""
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
            schema = {name: (tuple(value.shape), np.dtype("float32"))
                      for name, value in _new_encoder().state_dict().items()}
            head = {"head.weights": ((16, 64), np.dtype("float64")),
                    "head.bias": ((16,), np.dtype("float64"))}
            npy_items = [item for item in info if item.filename.endswith(".npy")]
            meta_items = [item for item in info if item.filename == _METADATA_FILENAME]
            if len(npy_items) + len(meta_items) != len(info):
                raise ValueError("Invalid model archive members")
            names = [item.filename[:-4] for item in npy_items]
            if set(names) not in (set(schema), set(schema) | set(head)):
                raise ValueError("Invalid model archive members")
            if meta_items and set(names) != (set(schema) | set(head)):
                raise ValueError("Metadata is only valid for archives with a classifier head")
            schema.update(head)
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


def _from_payload(payload, metadata=None):
    model = _new_encoder()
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
        resolved_metadata = _validate_metadata(metadata) if metadata is not None else dict(PERSONALIZATION_CONFIGS["standard"])
    elif metadata is not None:
        raise ValueError("Metadata is only valid for models with a classifier head")
    return MyoEModel(model, weights, bias, metadata=resolved_metadata)


def load_pretrained(path=None):
    """Load the 18-source seed-2101 encoder; fit a head before prediction."""
    path = files("myoe").joinpath("data/source-2101.npz") if path is None else path
    payload, metadata = _read_payload(path)
    model = _from_payload(payload, metadata=metadata)
    if _model_hash(model.encoder) != SOURCE_STATE_HASH or model.weights is not None:
        raise ValueError("Pretrained encoder identity does not match the verified source")
    return model


def save_model(model, path):
    if not isinstance(model, MyoEModel):
        raise TypeError("Expected a MyoEModel")
    arrays = {name: value.detach().cpu().numpy().copy() for name, value in model.encoder.state_dict().items()}
    if model.weights is not None:
        arrays.update({"head.weights": model.weights, "head.bias": model.bias})
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    if model.weights is not None and model.metadata is not None:
        meta = _validate_metadata(model.metadata)
        with zipfile.ZipFile(buffer, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(_METADATA_FILENAME, json.dumps(meta, sort_keys=True).encode("utf-8"))
    if hasattr(path, "write"):
        path.write(buffer.getvalue())
    else:
        Path(path).write_bytes(buffer.getvalue())


def load_model(path):
    """Load a schema-validated, non-pickle MyoE numeric archive."""
    payload, metadata = _read_payload(path)
    return _from_payload(payload, metadata=metadata)


def _sample_index(t):
    value = 2048 * t + Fraction(1, 2)
    return value.numerator // value.denominator


def preprocess(samples, sample_rate=2048):
    """Transform one 5-second, 16-channel physical-mV trial into 39 windows."""
    if sample_rate != 2048:
        raise ValueError("Expected 2048 Hz samples")
    x = np.asarray(samples, dtype=np.float64)
    if x.shape != (10240, 16) or not np.isfinite(x).all():
        raise ValueError("Expected finite (10240, 16) physical-mV samples")
    result = np.empty((39, 16, 20), dtype=np.float32)
    for k in range(39):
        edges = [_sample_index(Fraction(1, 2) + Fraction(k, 10) + Fraction(j, 100)) for j in range(21)]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                energy = np.stack([np.sqrt(np.mean(x[a:b] ** 2, axis=0, dtype=np.float64))
                                   for a, b in zip(edges[:-1], edges[1:])], axis=1)
                q = np.sqrt(np.mean(energy ** 2, dtype=np.float64))
                result[k] = (np.log1p(energy / q) if q > 0 else np.zeros_like(energy)).astype(np.float32)
            except FloatingPointError as exc:
                raise ValueError("Signal magnitude overflows preprocessing") from exc
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed windows")
    return result


def _windows(windows):
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (16, 20) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite windows with shape (N,16,20)")
    return np.ascontiguousarray(x)


def _calibration(windows, labels):
    x = _windows(windows)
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
    x, y = _calibration(windows, labels)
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
    x, y = _calibration(windows, labels)
    if not isinstance(seed, int) or not isinstance(participant, int) or not isinstance(draw, int) or participant < 1 or draw < 0:
        raise ValueError("seed, participant and draw must be integer stream coordinates")
    if model.weights is not None or _model_hash(model.encoder) != SOURCE_STATE_HASH:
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
    fitted.metadata = dict(config)
    return fitted


def predict_windows(model, windows):
    if model.weights is None or model.bias is None:
        raise ValueError("Fit a calibration head or personalize before prediction")
    x = _windows(windows)
    logits = _features(model.encoder, x) @ model.weights.T + model.bias
    probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return {"labels": logits.argmax(axis=1) + 1, "probabilities": probabilities}


def predict_recording(model, samples, sample_rate=2048):
    return predict_windows(model, preprocess(samples, sample_rate=sample_rate))
