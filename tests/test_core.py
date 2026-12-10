import io
import numpy as np
import pytest
import torch
import myoe
import json
import math
import zipfile
from myoe.core import PERSONALIZATION_CONFIGS, _learning_rate, _model_hash


def support(in_channels=32):
    rng = np.random.default_rng(42)
    x = np.abs(rng.normal(size=(16 * 39, in_channels, 20))).astype(np.float32)
    return x, np.repeat(np.arange(1, 17, dtype=np.int64), 39)


def test_version_exposed():
    assert myoe.__version__ == "0.3.0"


def test_preprocess_shape_zero_and_input_validation():
    assert np.array_equal(myoe.preprocess(np.zeros((10240, 16))), np.zeros((39, 32, 20), np.float32))
    assert np.array_equal(myoe.preprocess(np.zeros((10240, 16)), feature_set="rms16"), np.zeros((39, 16, 20), np.float32))
    with pytest.raises(ValueError): myoe.preprocess(np.zeros((10240,16)), feature_set="unknown")
    with pytest.raises(ValueError): myoe.preprocess(np.zeros((100,16)))
    with pytest.raises(ValueError): myoe.preprocess(np.zeros((10240,16)), 1000)
    x = np.zeros((10240,16)); x[0,0] = np.nan
    with pytest.raises(ValueError): myoe.preprocess(x)


def test_pretrained_head_roundtrip_and_deterministic_prediction():
    model = myoe.load_pretrained()
    assert model.feature_set == "rms_wl32" and model.in_channels == 32
    assert sum(p.numel() for p in model.encoder.parameters()) == 9504
    assert _model_hash(model.encoder) == 'e69200c093fe5e8c6deafeff482d5e7e110a2278f6cdd993b74edb8c1a8b9019'
    legacy_source = myoe.load_pretrained(feature_set="rms16")
    assert legacy_source.feature_set == "rms16" and legacy_source.in_channels == 16
    assert _model_hash(legacy_source.encoder) == '46efd84b1f06befb2e2c9ffa66dc37977cbb6d6a8e57e62d951ae99c88204178'
    x, y = support()
    with pytest.raises(ValueError): myoe.predict_windows(model, x)
    calibrated = myoe.fit_head(model, x, y)
    first = myoe.predict_windows(calibrated, x)
    assert first['probabilities'].shape == (len(x), 16)
    assert np.allclose(first['probabilities'].sum(axis=1), 1)
    buf = io.BytesIO(); myoe.save_model(calibrated, buf); buf.seek(0)
    restored = myoe.load_model(buf)
    second = myoe.predict_windows(restored, x)
    assert np.array_equal(first['labels'], second['labels'])
    assert np.array_equal(first['probabilities'], second['probabilities'])
    with pytest.raises(ValueError): myoe.fit_head(model, x, np.zeros(len(x),dtype=int))
    with pytest.raises(ValueError): myoe.predict_windows(calibrated, np.zeros((1,2,3)))


def test_untrusted_shapes_fail_closed():
    model = myoe.load_pretrained()
    buf = io.BytesIO()
    arrays = {name: value.detach().numpy() for name, value in model.encoder.state_dict().items()}
    arrays["head.weights"] = np.zeros(1)
    arrays["head.bias"] = np.zeros(16)
    np.savez(buf, **arrays)
    buf.seek(0)
    with pytest.raises(ValueError): myoe.load_model(buf)


def test_personalize_reproducible_and_progress():
    model = myoe.load_pretrained()
    x, y = support()
    calls=[]
    a = myoe.personalize(model, x, y, participant=17, draw=1, progress=lambda i, total: calls.append((i,total)))
    b = myoe.personalize(model, x, y, participant=17, draw=1)
    assert calls[0] == (1, 2000) and calls[-1] == (2000, 2000)
    assert _model_hash(a.encoder) == _model_hash(b.encoder)
    assert np.array_equal(a.weights, b.weights) and np.array_equal(a.bias, b.bias)
    assert model.weights is None
    with pytest.raises(ValueError): myoe.personalize(a, x, y)


def test_malicious_object_array_is_rejected():
    buf = io.BytesIO(); np.savez(buf, payload=np.array([object()],dtype=object)); buf.seek(0)
    with pytest.raises(ValueError): myoe.load_model(buf)


def test_extreme_signal_is_rejected():
    with pytest.raises(ValueError): myoe.preprocess(np.full((10240, 16), 1e308))


def test_missing_and_oversized_archives_are_rejected():
    missing=io.BytesIO(); np.savez(missing, example=np.zeros(1)); missing.seek(0)
    with pytest.raises(ValueError): myoe.load_model(missing)
    with pytest.raises(ValueError): myoe.load_model(io.BytesIO(b'x' * 2_000_001))


def test_malformed_shape_header_rejected_before_array_allocation():
    import zipfile
    model = myoe.load_pretrained()
    buf = io.BytesIO(); myoe.save_model(model, buf); buf.seek(0)
    bad = io.BytesIO()
    with zipfile.ZipFile(buf) as source, zipfile.ZipFile(bad, 'w') as target:
        for info in source.infolist():
            if info.filename == 'layers.0.weight.npy':
                header = io.BytesIO()
                np.lib.format.write_array_header_1_0(header, {'descr':'<f4','fortran_order':False,'shape':(999999999,)})
                target.writestr(info.filename, header.getvalue())
            else:
                target.writestr(info.filename, source.read(info))
    bad.seek(0)
    with pytest.raises(ValueError): myoe.load_model(bad)


def test_personalize_standard_matches_default_and_roundtrip():
    model = myoe.load_pretrained()
    x, y = support()
    default_model = myoe.personalize(model, x, y, participant=17, draw=1)
    explicit_standard = myoe.personalize(model, x, y, mode="standard", participant=17, draw=1)
    assert _model_hash(default_model.encoder) == _model_hash(explicit_standard.encoder)
    assert np.array_equal(default_model.weights, explicit_standard.weights)
    assert np.array_equal(default_model.bias, explicit_standard.bias)
    expected_meta = {
        **PERSONALIZATION_CONFIGS["standard"],
        "feature_set": "rms_wl32",
        "encoder_in_channels": 32,
    }
    assert default_model.personalization_mode == "standard"
    assert default_model.metadata == expected_meta
    buf = io.BytesIO()
    myoe.save_model(default_model, buf)
    buf.seek(0)
    restored = myoe.load_model(buf)
    assert _model_hash(restored.encoder) == _model_hash(default_model.encoder)
    assert np.array_equal(restored.weights, default_model.weights)
    assert np.array_equal(restored.bias, default_model.bias)
    assert restored.personalization_mode == "standard"
    assert restored.metadata == expected_meta


def test_personalize_fast_mode_schedule_determinism_and_roundtrip():
    assert math.isclose(_learning_rate(1), 0.001 / 100, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(_learning_rate(100), 0.001, rel_tol=0, abs_tol=1e-15)
    expected_1000 = 0.00001 + (0.001 - 0.00001) / 2 * (1 + math.cos(math.pi * 900 / 1900))
    assert math.isclose(_learning_rate(1000), expected_1000, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(_learning_rate(2000), 0.00001, rel_tol=0, abs_tol=1e-15)

    model = myoe.load_pretrained()
    x, y = support()
    calls = []
    fast_a = myoe.personalize(
        model, x, y, mode="fast", participant=17, draw=1,
        progress=lambda step, total: calls.append((step, total)),
    )
    fast_b = myoe.personalize(model, x, y, mode="fast", participant=17, draw=1)
    assert len(calls) == 1000 and calls[0] == (1, 1000) and calls[-1] == (1000, 1000)
    assert _model_hash(fast_a.encoder) == _model_hash(fast_b.encoder)
    assert np.array_equal(fast_a.weights, fast_b.weights)
    assert np.array_equal(fast_a.bias, fast_b.bias)
    assert fast_a.personalization_mode == "fast"
    assert fast_a.metadata == {
        "personalization_mode": "fast",
        "adaptation_steps": 1000,
        "warmup_steps": 100,
        "schedule_total_steps": 2000,
        "schedule_type": "truncated_from_2000_cosine",
        "peak_lr": 0.001,
        "min_lr": 0.00001,
        "feature_set": "rms_wl32",
        "encoder_in_channels": 32,
    }
    pred = myoe.predict_windows(fast_a, x[:16])
    assert pred["probabilities"].shape == (16, 16)
    assert np.allclose(pred["probabilities"].sum(axis=1), 1.0)
    assert np.all((pred["labels"] >= 1) & (pred["labels"] <= 16))

    buf = io.BytesIO()
    myoe.save_model(fast_a, buf)
    buf.seek(0)
    restored = myoe.load_model(buf)
    assert restored.personalization_mode == "fast"
    assert restored.metadata == fast_a.metadata
    assert _model_hash(restored.encoder) == _model_hash(fast_a.encoder)
    assert np.array_equal(restored.weights, fast_a.weights)
    assert np.array_equal(restored.bias, fast_a.bias)
    restored_pred = myoe.predict_windows(restored, x[:16])
    assert np.array_equal(pred["labels"], restored_pred["labels"])
    assert np.array_equal(pred["probabilities"], restored_pred["probabilities"])


def test_legacy_v010_and_v020_rms16_archives_load_predict_and_fail_closed():
    legacy_src = myoe.load_pretrained(feature_set="rms16")
    x16, y = support(in_channels=16)
    calibrated = myoe.fit_head(legacy_src, x16, y)
    arrays = {name: value.detach().cpu().numpy().copy() for name, value in calibrated.encoder.state_dict().items()}
    arrays["head.weights"] = calibrated.weights.copy()
    arrays["head.bias"] = calibrated.bias.copy()

    # 1. v0.1.0 legacy archive (no metadata.json)
    legacy_v010 = io.BytesIO()
    np.savez(legacy_v010, **arrays)
    legacy_v010.seek(0)
    with zipfile.ZipFile(legacy_v010) as archive:
        assert "metadata.json" not in archive.namelist()
    legacy_v010.seek(0)
    restored_v010 = myoe.load_model(legacy_v010)
    assert restored_v010.feature_set == "rms16" and restored_v010.in_channels == 16
    assert restored_v010.personalization_mode == "standard"
    assert restored_v010.metadata["feature_set"] == "rms16"
    assert restored_v010.metadata["encoder_in_channels"] == 16

    # 2. v0.2.0 legacy archive (7-key metadata.json without feature_set/encoder_in_channels)
    legacy_v020 = io.BytesIO(legacy_v010.getvalue())
    with zipfile.ZipFile(legacy_v020, "a") as archive:
        archive.writestr("metadata.json", json.dumps(PERSONALIZATION_CONFIGS["fast"]).encode("utf-8"))
    legacy_v020.seek(0)
    restored_v020 = myoe.load_model(legacy_v020)
    assert restored_v020.feature_set == "rms16" and restored_v020.in_channels == 16
    assert restored_v020.personalization_mode == "fast"

    # Both predict a 5-second recording seamlessly via auto-dispatched rms16 preprocessing
    rec = 0.05 * np.random.default_rng(77).standard_normal((10240, 16))
    p_orig = myoe.predict_recording(calibrated, rec)
    p_v010 = myoe.predict_recording(restored_v010, rec)
    p_v020 = myoe.predict_recording(restored_v020, rec)
    assert np.array_equal(p_orig["labels"], p_v010["labels"])
    assert np.array_equal(p_orig["labels"], p_v020["labels"])
    assert np.array_equal(p_orig["probabilities"], p_v010["probabilities"])

    # 3. Fail closed on mismatched feature_set / encoder_in_channels metadata
    for bad_meta in [
        {**PERSONALIZATION_CONFIGS["standard"], "feature_set": "rms_wl32", "encoder_in_channels": 32},
        {**PERSONALIZATION_CONFIGS["standard"], "feature_set": "rms_wl32", "encoder_in_channels": 16},
        {**PERSONALIZATION_CONFIGS["standard"], "feature_set": "unknown", "encoder_in_channels": 16},
    ]:
        bad_buf = io.BytesIO(legacy_v010.getvalue())
        with zipfile.ZipFile(bad_buf, "a") as archive:
            archive.writestr("metadata.json", json.dumps(bad_meta).encode("utf-8"))
        bad_buf.seek(0)
        with pytest.raises(ValueError):
            myoe.load_model(bad_buf)


@pytest.mark.parametrize("bad_mode", ["turbo", "", "FAST", None, 123])
def test_invalid_personalization_mode_raises(bad_mode):
    model = myoe.load_pretrained()
    x, y = support()
    with pytest.raises(ValueError, match="Unknown personalization mode"):
        myoe.personalize(model, x, y, mode=bad_mode)


def test_personalize_num_threads_opt_in_and_validation():
    model = myoe.load_pretrained()
    x, y = support()
    prev_threads = torch.get_num_threads()
    m2 = myoe.personalize(model, x, y, mode="fast", participant=17, draw=1, num_threads=2)
    assert torch.get_num_threads() == prev_threads
    assert m2.personalization_mode == "fast"
    pred = myoe.predict_windows(m2, x[:32])
    assert pred["probabilities"].shape == (32, 16)
    assert np.allclose(pred["probabilities"].sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="num_threads"):
        myoe.personalize(model, x, y, mode="fast", num_threads=0)


def test_malformed_metadata_in_archive_rejected():
    model = myoe.load_pretrained()
    x, y = support()
    calibrated = myoe.fit_head(model, x, y)
    base = io.BytesIO()
    myoe.save_model(calibrated, base)
    for bad_meta in [
        b"not json",
        json.dumps({"personalization_mode": "turbo"}).encode("utf-8"),
        b" " * 5000,
    ]:
        buf = io.BytesIO(base.getvalue())
        with zipfile.ZipFile(buf, "a") as archive:
            archive.writestr("metadata.json", bad_meta)
        buf.seek(0)
        with pytest.raises(ValueError):
            myoe.load_model(buf)


def test_preprocess_flatline_fortran_and_float32_edge_cases():
    const_out = myoe.preprocess(np.full((10240, 16), 0.123))
    assert np.isfinite(const_out).all() and np.all(const_out[:, 16:, :] == 0.0)
    rng = np.random.default_rng(9)
    sig = 0.05 * rng.standard_normal((10240, 16))
    assert np.array_equal(myoe.preprocess(sig), myoe.preprocess(np.asfortranarray(sig)))
    assert np.max(np.abs(myoe.preprocess(sig) - myoe.preprocess(sig.astype(np.float32)))) < 1e-5
