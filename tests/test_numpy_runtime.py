import io
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import myoe
from myoe.core import _features, _model_hash
from myoe.numpy_runtime import (
    NumPyMyoEModel,
    load_numpy_model,
    preprocess_recording_numpy,
)


def _fitted_torch_model():
    rng = np.random.default_rng(42)
    x = np.abs(rng.normal(size=(16 * 39, 16, 20))).astype(np.float32)
    y = np.repeat(np.arange(1, 17, dtype=np.int64), 39)
    return myoe.fit_head(myoe.load_pretrained(), x, y), x


def test_numpy_runtime_matches_pytorch_embeddings_logits_and_probabilities():
    torch_model, x = _fitted_torch_model()
    buf = io.BytesIO()
    myoe.save_model(torch_model, buf)
    buf.seek(0)
    np_model = load_numpy_model(buf)

    assert np_model.encoder_hash() == _model_hash(torch_model.encoder)

    # Single window
    torch_emb_1 = _features(torch_model.encoder, x[:1])
    np_emb_1 = np_model.encode(x[:1])
    assert np.max(np.abs(torch_emb_1 - np_emb_1)) <= 1e-5

    torch_pred_1 = myoe.predict_windows(torch_model, x[:1])
    np_pred_1 = np_model.predict_windows(x[:1])
    assert np.array_equal(torch_pred_1["labels"], np_pred_1["labels"])
    assert np.max(np.abs(torch_pred_1["probabilities"] - np_pred_1["probabilities"])) <= 1e-5

    # Batch of windows
    torch_emb_b = _features(torch_model.encoder, x[:64])
    np_emb_b = np_model.encode(x[:64])
    assert np.max(np.abs(torch_emb_b - np_emb_b)) <= 1e-5

    torch_logits_b = torch_emb_b @ torch_model.weights.T + torch_model.bias
    np_logits_b = np_model.logits_from_windows(x[:64])
    assert np.max(np.abs(torch_logits_b - np_logits_b)) <= 1e-5

    torch_pred_b = myoe.predict_windows(torch_model, x[:64])
    np_pred_b = np_model.predict_windows(x[:64])
    assert np.array_equal(torch_pred_b["labels"], np_pred_b["labels"])
    assert np.max(np.abs(torch_pred_b["probabilities"] - np_pred_b["probabilities"])) <= 1e-5

    # Full 5-second recording (both (10240, 16) and (16, 10240))
    rng = np.random.default_rng(11)
    recording = 0.05 * rng.standard_normal((10240, 16))
    assert np.array_equal(myoe.preprocess(recording), preprocess_recording_numpy(recording))
    assert np.array_equal(myoe.preprocess(recording), preprocess_recording_numpy(recording.T))

    torch_rec = myoe.predict_recording(torch_model, recording)
    np_rec = np_model.predict_recording(recording)
    assert np.array_equal(torch_rec["labels"], np_rec["labels"])
    assert np.max(np.abs(torch_rec["probabilities"] - np_rec["probabilities"])) <= 1e-5


def test_numpy_runtime_loads_v010_and_v020_archives_and_rejects_malformed():
    torch_model, _ = _fitted_torch_model()
    # Legacy v0.1.0 archive (no metadata.json)
    arrays = {k: v.detach().cpu().numpy().copy() for k, v in torch_model.encoder.state_dict().items()}
    arrays["head.weights"] = torch_model.weights.copy()
    arrays["head.bias"] = torch_model.bias.copy()
    legacy_buf = io.BytesIO()
    np.savez(legacy_buf, **arrays)
    legacy_buf.seek(0)
    legacy_model = load_numpy_model(legacy_buf)
    assert legacy_model.personalization_mode == "standard"

    # Malformed object array fails closed
    bad = io.BytesIO()
    np.savez(bad, payload=np.array([object()], dtype=object))
    bad.seek(0)
    with pytest.raises(ValueError):
        load_numpy_model(bad)

    # Oversized archive fails closed
    with pytest.raises(ValueError):
        load_numpy_model(io.BytesIO(b"x" * 2_000_001))


def test_zero_pytorch_subprocess_inference(tmp_path):
    torch_model, _ = _fitted_torch_model()
    model_path = tmp_path / "personalized.npz"
    myoe.save_model(torch_model, model_path)

    repo_root = str(Path(__file__).resolve().parents[1])
    code = f"""
import sys
sys.modules["torch"] = None
sys.path.insert(0, {repo_root!r})
import numpy as np
from myoe import load_numpy_model, ContinuousPredictor, StreamingSession

model = load_numpy_model({str(model_path)!r})
rng = np.random.default_rng(7)
rec = 0.05 * rng.standard_normal((10240, 16))
out = model.predict_recording(rec)
assert out["labels"].shape == (39,)
assert out["probabilities"].shape == (39, 16)
assert np.allclose(out["probabilities"].sum(axis=1), 1.0)

pred = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45)
t_out = pred.predict_recording(rec)
assert len(t_out.steps) == 39

stream = StreamingSession(model, smoothing_alpha=0.5, min_confidence=0.45)
steps = stream.push_samples(rec[1024:9216].T)
assert len(steps) == 39
assert "torch" not in sys.modules or sys.modules["torch"] is None
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in proc.stdout
