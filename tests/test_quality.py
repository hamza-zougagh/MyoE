import numpy as np
import pytest

import myoe
from demo.data import synthetic_calibration, synthetic_recording
from myoe import assess_calibration_quality, assess_recording_quality


def _clean_recording(seed=10):
    rng = np.random.default_rng(seed)
    return 0.05 * rng.standard_normal((10240, 16))


def test_clean_signal_and_synthetic_examples_pass_quality():
    rec = _clean_recording()
    original_copy = rec.copy()
    report = assess_recording_quality(rec)
    assert report.status == "ok"
    assert report.issues == []
    assert report.flagged_channels == []
    assert np.array_equal(rec, original_copy)  # strictly diagnostic, no mutation
    assert report.to_dict()["status"] == "ok"

    # Built-in synthetic examples pass without distorting default thresholds
    cal, labels = synthetic_calibration()
    cal_report = assess_calibration_quality(cal, labels)
    assert cal_report.status == "ok"
    assert cal_report.missing_gestures == []
    assert assess_recording_quality(synthetic_recording(1, seed=29)).status == "ok"


def test_detects_nan_and_inf():
    for bad_val in (np.nan, np.inf, -np.inf):
        rec = _clean_recording()
        rec[2000, 3] = bad_val
        report = assess_recording_quality(rec)
        assert report.status == "error"
        assert 4 in report.flagged_channels
        assert any(i.code == "non_finite" and i.channel == 4 and i.severity == "error" for i in report.issues)


def test_detects_zeroed_detached_channel():
    rec = _clean_recording()
    rec[:, 5] = 0.0
    report = assess_recording_quality(rec)
    assert report.status == "error"
    assert 6 in report.flagged_channels
    codes = {i.code for i in report.issues if i.channel == 6}
    assert "channel_dropout" in codes
    assert "low_relative_rms" in codes
    assert "channel_flatline" in codes


def test_detects_10x_spike_channel():
    rec = _clean_recording()
    rec[:, 2] *= 10.0
    report = assess_recording_quality(rec)
    assert report.status == "error"
    assert 3 in report.flagged_channels
    assert any(i.code == "high_relative_rms" and i.channel == 3 and i.severity == "error" for i in report.issues)


def test_detects_clipped_channel():
    rec = _clean_recording()
    # Clip channel F8 tightly so > 5% of samples sit at the +/- rails
    rec[:, 7] = np.clip(rec[:, 7], -0.05, 0.05)
    report = assess_recording_quality(rec)
    assert report.status == "warning"
    assert 8 in report.flagged_channels
    assert any(i.code == "rail_clipping" and i.channel == 8 and i.severity == "warning" for i in report.issues)


def test_detects_elevated_dc_offset():
    rec = _clean_recording()
    rec[:, 0] += 0.02  # DC / RMS ~ 0.37 >> 0.05
    report = assess_recording_quality(rec)
    assert report.status == "warning"
    assert 1 in report.flagged_channels
    assert any(i.code == "elevated_dc_offset" and i.channel == 1 and i.severity == "warning" for i in report.issues)


def test_calibration_coverage_balance_and_separability():
    cal, labels = synthetic_calibration()
    # Missing gesture
    missing_report = assess_calibration_quality(cal[:15], labels[:15])
    assert missing_report.status == "error"
    assert missing_report.missing_gestures == [16]
    assert any(i.code == "missing_gestures" for i in missing_report.issues)

    # Unbalanced repetitions
    unbal_recs = np.concatenate([cal, cal[:1]], axis=0)
    unbal_labels = np.concatenate([labels, labels[:1]], axis=0)
    unbal_report = assess_calibration_quality(unbal_recs, unbal_labels)
    assert unbal_report.status == "warning"
    assert any(i.code == "unbalanced_repetitions" for i in unbal_report.issues)

    # Low separability advisory warning: identical noise across all 16 classes
    noisy = np.stack([_clean_recording(seed=100 + i) for i in range(16)], axis=0)
    windows = np.concatenate([myoe.preprocess(r) for r in noisy], axis=0)
    targets = np.repeat(labels, 39)
    model = myoe.fit_head(myoe.load_pretrained(), windows, targets)
    sep_report = assess_calibration_quality(noisy, labels, model=model)
    assert sep_report.mean_cosine_margin is not None
    assert sep_report.separability_threshold == 0.20
    assert sep_report.mean_cosine_margin < 0.20
    assert any(i.code == "low_embedding_separability" and i.severity == "warning" for i in sep_report.issues)

    # Multi-shot uses 0.12 threshold
    multi_noisy = np.concatenate([noisy, noisy], axis=0)
    multi_labels = np.concatenate([labels, labels], axis=0)
    multi_report = assess_calibration_quality(multi_noisy, multi_labels, model=model)
    assert multi_report.separability_threshold == 0.12


def test_quality_input_validation():
    with pytest.raises(ValueError):
        assess_recording_quality(np.zeros((100, 16)))
    with pytest.raises(ValueError):
        assess_recording_quality(np.zeros((10240, 16)), sample_rate=1000)
    with pytest.raises(ValueError):
        assess_calibration_quality(np.zeros((10240, 16)), np.array([1]))
