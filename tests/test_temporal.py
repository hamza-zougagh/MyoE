import numpy as np
import pytest

import myoe
from myoe import ContinuousPredictor, TemporalConfig


def _fitted_model():
    rng = np.random.default_rng(7)
    x = np.abs(rng.normal(size=(16 * 39, 32, 20))).astype(np.float32)
    y = np.repeat(np.arange(1, 17, dtype=np.int64), 39)
    return myoe.fit_head(myoe.load_pretrained(), x, y), x


def test_temporal_config_validation():
    cfg = TemporalConfig(smoothing_alpha=0.5, min_confidence=0.45, min_dwell=2)
    assert cfg.smoothing_alpha == 0.5
    assert cfg.min_confidence == 0.45
    assert cfg.min_dwell == 2

    TemporalConfig(smoothing_alpha=None, min_confidence=None, min_dwell=1)
    TemporalConfig(smoothing_alpha=1.0, min_confidence=0.0, min_dwell=1)

    for bad_alpha in [0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.5"]:
        with pytest.raises(ValueError):
            TemporalConfig(smoothing_alpha=bad_alpha)
    for bad_conf in [-0.01, 1.01, float("nan"), float("inf"), False, "0.45"]:
        with pytest.raises(ValueError):
            TemporalConfig(min_confidence=bad_conf)
    for bad_dwell in [0, -1, 1.5, True, "2"]:
        with pytest.raises(ValueError):
            TemporalConfig(min_dwell=bad_dwell)


def test_continuous_predictor_requires_fitted_head():
    source = myoe.load_pretrained()
    with pytest.raises(ValueError):
        ContinuousPredictor(source)


def test_causal_invariance_and_reset_determinism():
    model, x = _fitted_model()
    prefix = x[:12]
    future_a = x[12:24]
    future_b = np.abs(np.random.default_rng(999).normal(size=(12, 32, 20))).astype(np.float32)

    p1 = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=2)
    out_a = [p1.update_window(w) for w in np.concatenate([prefix, future_a], axis=0)]

    p2 = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=2)
    out_b = [p2.update_window(w) for w in np.concatenate([prefix, future_b], axis=0)]

    for i in range(len(prefix)):
        assert out_a[i].predicted_label == out_b[i].predicted_label
        assert out_a[i].raw_label == out_b[i].raw_label
        assert out_a[i].abstained == out_b[i].abstained
        assert out_a[i].confidence == out_b[i].confidence
        assert np.array_equal(out_a[i].probabilities, out_b[i].probabilities)
        assert np.array_equal(out_a[i].smoothed_logits, out_b[i].smoothed_logits)

    # Reset restores identical trajectory
    p1.reset()
    out_a_reset = [p1.update_window(w) for w in prefix]
    for i in range(len(prefix)):
        assert out_a_reset[i].predicted_label == out_a[i].predicted_label
        assert np.array_equal(out_a_reset[i].smoothed_logits, out_a[i].smoothed_logits)


def test_alpha_one_and_disabled_abstention_match_raw_predict_windows():
    model, x = _fitted_model()
    windows = x[:20]
    raw = myoe.predict_windows(model, windows)

    for alpha in (1.0, None):
        for min_conf in (0.0, None):
            pred = ContinuousPredictor(model, smoothing_alpha=alpha, min_confidence=min_conf, min_dwell=1)
            steps = [pred.update_window(w) for w in windows]
            assert [s.predicted_label for s in steps] == raw["labels"].tolist()
            assert [s.raw_label for s in steps] == raw["labels"].tolist()
            assert not any(s.abstained for s in steps)
            probs = np.stack([s.probabilities for s in steps], axis=0)
            assert np.allclose(probs, raw["probabilities"], rtol=0, atol=1e-6)


def test_abstention_threshold_and_min_dwell_behavior():
    model, _ = _fitted_model()
    # Deterministic logits sequence to test dwell=2 and abstention cleanly
    p = ContinuousPredictor(model, smoothing_alpha=1.0, min_confidence=0.60, min_dwell=2)

    def make_logits(top_cls, gap):
        v = np.zeros(16, dtype=np.float64)
        v[top_cls - 1] = gap
        return v

    # High-confidence sequence: A, B (single glitch -> stays A), A, B, B (switches to B)
    seq = [
        make_logits(1, 5.0),
        make_logits(2, 5.0),
        make_logits(1, 5.0),
        make_logits(2, 5.0),
        make_logits(2, 5.0),
        make_logits(2, 0.1),  # low confidence -> abstained
    ]
    steps = [p._step_from_logits(logits) for logits in seq]
    assert [s.predicted_label for s in steps[:5]] == [1, 1, 1, 1, 2]
    assert not any(s.abstained for s in steps[:5])
    assert steps[5].abstained is True
    assert steps[5].predicted_label is None
    assert steps[5].confidence < 0.60


def test_predict_recording_matches_window_updates_and_summary():
    model, _ = _fitted_model()
    rng = np.random.default_rng(123)
    recording = 0.05 * rng.standard_normal((10240, 16))
    windows = myoe.preprocess(recording)

    p_rec = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=1)
    rec_out = p_rec.predict_recording(recording, reset=True)

    p_win = ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=1)
    win_steps = [p_win.update_window(w) for w in windows]

    assert len(rec_out.steps) == 39
    assert rec_out.predicted_labels == [s.predicted_label for s in win_steps]
    assert np.array_equal(rec_out.raw_labels, np.asarray([s.raw_label for s in win_steps]))
    assert np.allclose(rec_out.probabilities, np.stack([s.probabilities for s in win_steps], axis=0), atol=1e-6)
    assert np.isclose(rec_out.coverage + rec_out.abstain_rate, 1.0)
    assert 0.0 <= rec_out.flip_rate <= 1.0
    assert 0.0 <= rec_out.raw_flip_rate <= 1.0
    as_dict = rec_out.to_dict()
    assert "coverage" in as_dict and "flip_rate" in as_dict and "majority_label" in as_dict


def test_continuous_predictor_rejects_channel_mismatch():
    model32, x32 = _fitted_model()
    rng = np.random.default_rng(17)
    x16 = np.abs(rng.normal(size=(16 * 39, 16, 20))).astype(np.float32)
    y = np.repeat(np.arange(1, 17, dtype=np.int64), 39)
    model16 = myoe.fit_head(myoe.load_pretrained(feature_set="rms16"), x16, y)
    with pytest.raises(ValueError):
        ContinuousPredictor(model32).update_window(x16[0])
    with pytest.raises(ValueError):
        ContinuousPredictor(model16).update_window(x32[0])
