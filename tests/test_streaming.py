import io

import numpy as np
import pytest

import myoe
from myoe import ContinuousPredictor, StreamingSession, load_numpy_model


def _models():
    rng = np.random.default_rng(13)
    x = np.abs(rng.normal(size=(16 * 39, 16, 20))).astype(np.float32)
    y = np.repeat(np.arange(1, 17, dtype=np.int64), 39)
    torch_model = myoe.fit_head(myoe.load_pretrained(), x, y)
    buf = io.BytesIO()
    myoe.save_model(torch_model, buf)
    buf.seek(0)
    np_model = load_numpy_model(buf)
    return torch_model, np_model


@pytest.mark.parametrize("chunk_size", [1, 17, 32, 64, 256, 1000, 8192])
def test_streaming_session_strict_chunk_size_invariance(chunk_size):
    torch_model, np_model = _models()
    rng = np.random.default_rng(99)
    recording = 0.05 * rng.standard_normal((10240, 16))
    cropped_ch_first = recording[1024:9216].T  # (16, 8192), exact 0.5-4.5s crop

    batch_out = ContinuousPredictor(
        torch_model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=2
    ).predict_recording(recording, reset=True)

    session = StreamingSession(
        np_model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=2
    )
    streamed = []
    for start in range(0, cropped_ch_first.shape[1], chunk_size):
        streamed.extend(session.push_samples(cropped_ch_first[:, start : start + chunk_size]))

    assert len(streamed) == len(batch_out.steps) == 39
    assert [s.predicted_label for s in streamed] == batch_out.predicted_labels
    assert [s.raw_label for s in streamed] == batch_out.raw_labels.tolist()
    assert [s.abstained for s in streamed] == batch_out.abstained.tolist()
    stream_probs = np.stack([s.probabilities for s in streamed], axis=0)
    assert np.max(np.abs(stream_probs - batch_out.probabilities)) <= 1e-5


def test_streaming_session_reset_empty_chunk_and_backends():
    torch_model, np_model = _models()
    rng = np.random.default_rng(5)
    cropped = (0.05 * rng.standard_normal((8192, 16))).T

    # Works with both PyTorch model (auto->numpy and explicit torch) and NumPy model
    for model, backend in [(torch_model, "auto"), (torch_model, "torch"), (np_model, "numpy")]:
        s = StreamingSession(model, backend=backend)
        assert s.push_samples(np.zeros((16, 0))) == []
        first = s.push_samples(cropped[:, :1024])
        s.reset()
        second = s.push_samples(cropped[:, :1024])
        assert len(first) == len(second) > 0
        assert [a.predicted_label for a in first] == [b.predicted_label for b in second]
        assert np.allclose(
            np.stack([a.probabilities for a in first]),
            np.stack([b.probabilities for b in second]),
            atol=1e-12,
        )

    with pytest.raises(ValueError):
        StreamingSession(np_model, backend="torch")
    with pytest.raises(ValueError):
        StreamingSession(np_model).push_samples(np.zeros((8, 64)))


def test_streaming_session_optional_window_quality_flags():
    _, np_model = _models()
    rng = np.random.default_rng(21)
    cropped = (0.05 * rng.standard_normal((1024, 16))).T
    cropped[0, :] = 0.0  # flatlined channel F1

    s = StreamingSession(np_model, check_window_quality=True)
    steps = s.push_samples(cropped)
    assert len(steps) > 0
    assert len(s.window_quality_flags) == len(steps)
    assert all("channel_flatline" in flags for _, flags in s.window_quality_flags)
