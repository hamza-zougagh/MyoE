"""Measure personalization and batch-one inference latency on fabricated CPU data."""
import io, json, platform, time
import numpy as np
from fractions import Fraction
import torch
import myoe


def measure(fn):
    for _ in range(100):
        fn()
    values = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return {'median_ms': float(np.median(values)), 'p95_ms': float(np.quantile(values, .95))}


def benchmark_mode(source, signal, x, y, mode):
    start = time.perf_counter()
    model = myoe.personalize(source, x, y, mode=mode, seed=2101, num_threads=1)
    personalization_seconds = time.perf_counter() - start

    start_2t = time.perf_counter()
    myoe.personalize(source, x, y, mode=mode, seed=2101, num_threads=2)
    personalization_seconds_2t = time.perf_counter() - start_2t

    def model_one():
        return myoe.predict_windows(model, x[:1])

    def single_window():
        edges = [int(2048 * (Fraction(1, 2) + Fraction(j, 100)) + Fraction(1, 2)) for j in range(21)]
        energy = np.stack([np.sqrt(np.mean(signal[a:b] ** 2, axis=0, dtype=np.float64))
                           for a, b in zip(edges[:-1], edges[1:])], axis=1)
        q = np.sqrt(np.mean(energy ** 2, dtype=np.float64))
        return (np.log1p(energy / q) if q > 0 else np.zeros_like(energy)).astype(np.float32)

    assert np.array_equal(single_window(), myoe.preprocess(signal)[0])

    def window_and_predict():
        return myoe.predict_windows(model, single_window()[None])

    buf = io.BytesIO()
    myoe.save_model(model, buf)
    buf.seek(0)
    np_model = myoe.load_numpy_model(buf)

    def numpy_window_and_predict():
        return np_model.predict_windows(single_window()[None])

    predictor = myoe.ContinuousPredictor(model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=1)
    first_window = x[0]

    def causal_step():
        return predictor.update_window(first_window)

    sample_logits = predictor._window_to_logits(first_window)

    def causal_postprocess_only():
        return predictor._step_from_logits(sample_logits)

    return {
        'personalization_mode': model.personalization_mode,
        'adaptation_steps': model.metadata['adaptation_steps'],
        'personalization_seconds': round(personalization_seconds, 4),
        'personalization_seconds_2threads': round(personalization_seconds_2t, 4),
        'model_batch_one': measure(model_one),
        'single_window_with_preprocessing_torch': measure(window_and_predict),
        'single_window_with_preprocessing_numpy': measure(numpy_window_and_predict),
        'causal_step_end_to_end': measure(causal_step),
        'causal_postprocess_overhead': measure(causal_postprocess_only),
        'full_recording': measure(lambda: myoe.predict_recording(model, signal)),
        'personalized_npz_bytes': len(buf.getvalue()),
        'parameters': sum(v.numel() for v in model.encoder.parameters()) + 1040,
    }


def benchmark_streaming(np_model, signal, chunk_size=32):
    cropped = np.ascontiguousarray(signal[1024:9216].T)  # (16, 8192)
    chunks = [cropped[:, i : i + chunk_size] for i in range(0, cropped.shape[1], chunk_size)]
    session = myoe.StreamingSession(np_model, smoothing_alpha=0.5, min_confidence=0.45, min_dwell=1)

    def run_stream():
        session.reset()
        emitted = 0
        for ch in chunks:
            emitted += len(session.push_samples(ch))
        return emitted

    for _ in range(10):
        assert run_stream() == 39
    stream_ms = []
    for _ in range(100):
        t0 = time.perf_counter_ns()
        run_stream()
        stream_ms.append((time.perf_counter_ns() - t0) / 1e6)
    med_total = float(np.median(stream_ms))
    p95_total = float(np.quantile(stream_ms, 0.95))
    return {
        'chunk_size_samples': chunk_size,
        'chunk_duration_ms': round(1000.0 * chunk_size / 2048.0, 2),
        'hops_per_recording': 39,
        'total_4s_stream_median_ms': round(med_total, 4),
        'total_4s_stream_p95_ms': round(p95_total, 4),
        'per_hop_median_ms': round(med_total / 39.0, 4),
        'per_hop_p95_ms': round(p95_total / 39.0, 4),
        'realtime_factor': round(4000.0 / med_total, 1),
    }


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    signal = rng.normal(size=(10240, 16))
    x = np.concatenate([myoe.preprocess(signal) for _ in range(16)])
    y = np.repeat(np.arange(1, 17), 39)
    source = myoe.load_pretrained()
    modes = {mode: benchmark_mode(source, signal, x, y, mode) for mode in ('standard', 'fast')}
    speedup = modes['standard']['personalization_seconds'] / modes['fast']['personalization_seconds']
    quality_timing = measure(lambda: myoe.assess_recording_quality(signal))

    fitted = myoe.fit_head(source, x, y)
    buf = io.BytesIO()
    myoe.save_model(fitted, buf)
    buf.seek(0)
    np_model = myoe.load_numpy_model(buf)
    streaming_timing = benchmark_streaming(np_model, signal, chunk_size=32)

    result = {
        'scope': 'synthetic; full public API, one CPU thread (plus 2-thread personalization check)',
        'platform': platform.platform(),
        'processor': platform.processor(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'myoe': myoe.__version__,
        'personalization_speedup': round(speedup, 3),
        'recording_quality_check': quality_timing,
        'streaming_32_sample_chunks': streaming_timing,
        'modes': modes,
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
