"""Explore MyoE with five-second, 16-channel recordings."""
from io import BytesIO
import time

import numpy as np
import pandas as pd
import streamlit as st

from demo.data import FS, confusion_matrix, labels_for_windows, load_archive, synthetic_calibration, synthetic_recording
from myoe import (
    ContinuousPredictor,
    assess_calibration_quality,
    assess_recording_quality,
    fit_head,
    load_model,
    load_pretrained,
    personalize,
    predict_recording,
    preprocess,
)

st.set_page_config(page_title='MyoE | Recorded signal lab', page_icon='〰️', layout='wide')
st.markdown('''<style>
.stApp {background:#f5f9f8;color:#183331}
.block-container {max-width:1320px;padding-top:2rem}
h1,h2,h3 {letter-spacing:-0.035em;color:#123532}
[data-testid="stSidebar"] {background:#eaf4f2;border-right:1px solid #d1e4df}
[data-testid="stMetric"] {background:#fff;border:1px solid #dbeae7;border-radius:12px;padding:14px}
.stButton button, .stDownloadButton button {border-radius:9px}
.small-note {font-size:.88rem;color:#58716d}
</style>''', unsafe_allow_html=True)

st.title('MyoE')
st.caption('Lightweight cross-user sEMG recognition · recorded-signal workspace')
st.info('Recorded replay only. This research demonstration is not a medical device or live prosthetic controller.')

with st.sidebar:
    st.subheader('Recording workspace')
    input_type = st.radio('Data source', ['Synthetic example', 'Upload recordings'])
    st.caption('Signals use 16 forearm channels, sampled at 2,048 Hz, in physical mV. Each recording is exactly five seconds.')
    calibration_upload = query_upload = None
    if input_type == 'Upload recordings':
        calibration_upload = st.file_uploader('Calibration archive (.npz)', type=['npz'], key='cal')
        query_upload = st.file_uploader('Recorded signal (.npz)', type=['npz'], key='query')
        with st.expander('Required archive fields'):
            st.code('Calibration: signals (16, 10240, 16), labels (16,)\nRecording: signal (10240, 16), optional labels scalar or (39,)')
            st.caption('Labels are integer gestures 1–16. Calibration contains one recording per gesture.')
    else:
        gesture = st.selectbox('Synthetic example gesture', range(1, 17), format_func=lambda x: f'Gesture {x:02d}')
        st.warning('Synthetic recordings are fabricated to demonstrate the interface. Their metrics have no clinical or scientific meaning.')
    st.divider()
    model_upload = st.file_uploader('Import personalized model', type=['npz'], key='model')
    if model_upload and st.button('Load model', use_container_width=True):
        try:
            loaded = load_model(BytesIO(model_upload.getvalue()))
            st.session_state.personalized = loaded
            st.session_state.pop('baseline', None)
            st.session_state.pop('personalization_seconds', None)
            mode_label = loaded.personalization_mode or 'unknown'
            fs_label = loaded.feature_set
            legacy_tag = ' · legacy' if fs_label == 'rms16' else ''
            st.success(f'Personalized model loaded (mode: {mode_label}, features: {fs_label}{legacy_tag}).')
        except Exception as exc:
            st.error(f'Unable to load model: {exc}')
    if 'personalized' in st.session_state:
        stream = BytesIO()
        try:
            st.session_state.personalized.save(stream)
            st.download_button('Export personalized model', stream.getvalue(), 'myoe-personalized.npz',
                               mime='application/octet-stream', use_container_width=True)
        except Exception as exc:
            st.error(f'Unable to export model: {exc}')

try:
    source = load_pretrained()
except Exception as exc:
    source = None
    st.error(f'The pretrained checkpoint could not be loaded: {exc}')

@st.cache_data(show_spinner=False)
def example_calibration():
    return synthetic_calibration()


@st.cache_data(show_spinner=False)
def example_recording(gesture):
    return synthetic_recording(gesture, seed=29)


if input_type == 'Synthetic example':
    calibration, calibration_labels = example_calibration()
    recording = example_recording(gesture)
    truth = np.full(39, gesture, dtype=np.int64)
else:
    calibration = calibration_labels = recording = truth = None
    try:
        if calibration_upload:
            calibration, calibration_labels = load_archive(calibration_upload.getvalue(), 'calibration')
        if query_upload:
            recording, labels = load_archive(query_upload.getvalue(), 'recording')
            truth = labels_for_windows(labels)
    except (ValueError, KeyError, OSError) as exc:
        st.error(f'Invalid input archive: {exc}')

cal_col, status_col = st.columns([2, 1])
with cal_col:
    st.subheader('Personalization')
    st.write('One labeled calibration recording per gesture is used to fit a baseline head and adapt the encoder.')
    mode_choice = st.radio(
        'Personalization Mode',
        ['Standard (default)', 'Fast (~1.7-1.9x faster)'],
        horizontal=True,
    )
    selected_mode = 'fast' if mode_choice.startswith('Fast') else 'standard'
    st.caption(
        '`Fast` uses 1,000 updates on the same 2,000-step cosine schedule and is recommended primarily for '
        '1-shot/interactive use based on exploratory GRABMyo Session 1 benchmarks; `Standard` remains '
        'recommended for multi-repetition calibration.'
    )
    ready = source is not None and calibration is not None
    if st.button('Personalize model', disabled=not ready, type='primary'):
        try:
            progress = st.progress(0, text='Preparing calibration windows')
            windows = np.concatenate([preprocess(record) for record in calibration], axis=0)
            targets = np.repeat(calibration_labels, 39)
            st.session_state.baseline = fit_head(source, windows, targets)
            def report(step, total):
                if step == total or step % 20 == 0:
                    progress.progress(step / total, text=f'Personalizing ({selected_mode}) · {step:,} / {total:,} updates')
            start = time.perf_counter()
            st.session_state.personalized = personalize(source, windows, targets, mode=selected_mode, seed=2101, progress=report)
            st.session_state.personalization_seconds = time.perf_counter() - start
            progress.progress(1.0, text='Personalization complete')
        except Exception as exc:
            st.error(f'Personalization failed: {exc}')
with status_col:
    st.subheader('Model status')
    current_model = st.session_state.get('personalized')
    state = 'Personalized' if current_model is not None else 'Awaiting calibration'
    st.write(f'**{state}**')
    if current_model is not None and current_model.personalization_mode is not None:
        steps = current_model.metadata.get('adaptation_steps') if current_model.metadata else None
        step_note = f' ({steps:,} updates)' if steps else ''
        n_params = sum(v.numel() for v in current_model.encoder.parameters()) + 1040
        legacy_note = ' · legacy' if current_model.feature_set == 'rms16' else ''
        st.caption(f'Personalization mode: **{current_model.personalization_mode}**{step_note}')
        st.caption(f'Features: **{current_model.feature_set}** ({current_model.in_channels} ch{legacy_note}) · {n_params:,} params')
    elif source is not None:
        st.caption(f'Source encoder: **{source.feature_set}** ({source.in_channels} ch · 9,504 encoder / 10,544 total params)')
    if 'personalization_seconds' in st.session_state:
        st.caption(f"Adaptation time {st.session_state.personalization_seconds:.1f} s · CPU")
    st.caption('The before view uses a calibration-fitted head on the frozen source encoder.')

st.divider()
st.subheader('Recorded signal')
if recording is None:
    st.info('Select a synthetic example or upload a recording to view its waveform.')
    st.stop()

rec_quality = assess_recording_quality(recording)
cal_quality = (
    assess_calibration_quality(calibration, calibration_labels, model=st.session_state.get('personalized'))
    if calibration is not None and calibration_labels is not None
    else None
)
overall_status = 'error' if (rec_quality.status == 'error' or (cal_quality and cal_quality.status == 'error')) else (
    'warning' if (rec_quality.status == 'warning' or (cal_quality and cal_quality.status == 'warning')) else 'ok'
)
status_badges = {'ok': '🟢 OK', 'warning': '🟡 WARNING', 'error': '🔴 ERROR'}
with st.expander(f'Signal & Calibration Quality Diagnostics · {status_badges[overall_status]}', expanded=(overall_status != 'ok')):
    st.caption('Diagnostic only — these advisory checks do not drop channels, impute samples, or alter model inputs or predictions.')
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        st.markdown(f'**Recording status:** {status_badges[rec_quality.status]}')
        if rec_quality.flagged_channels:
            st.write('Flagged channels: ' + ', '.join(f'F{c}' for c in rec_quality.flagged_channels))
        if rec_quality.issues:
            for issue in rec_quality.issues:
                prefix = 'Error' if issue.severity == 'error' else 'Warning'
                st.write(f'- **{prefix}** (`{issue.code}`): {issue.message}')
        else:
            st.write('All 16 channels passed recording quality checks.')
    with q_col2:
        if cal_quality is not None:
            st.markdown(f'**Calibration status:** {status_badges[cal_quality.status]}')
            if cal_quality.mean_cosine_margin is not None:
                st.write(
                    f'Adapted-embedding cosine margin: **{cal_quality.mean_cosine_margin:.3f}** '
                    f'(advisory threshold `{cal_quality.separability_threshold:.2f}`)'
                )
            if cal_quality.issues:
                for issue in cal_quality.issues[:10]:
                    prefix = 'Error' if issue.severity == 'error' else 'Warning'
                    st.write(f'- **{prefix}** (`{issue.code}`): {issue.message}')
                if len(cal_quality.issues) > 10:
                    st.caption(f'... and {len(cal_quality.issues) - 10} more calibration issue(s).')
            else:
                st.write('Calibration recordings and class coverage passed all checks.')
        else:
            st.write('Upload or select calibration recordings to inspect calibration quality.')

selection = st.multiselect('Channels', list(range(1, 17)), default=[1, 2, 3, 4], format_func=lambda c: f'F{c}')
if selection:
    indices = np.arange(0, len(recording), 8)
    frame = pd.DataFrame({f'F{c}': recording[indices, c - 1] for c in selection}, index=indices / FS)
    frame.index.name = 'Time (s)'
    st.line_chart(frame, height=230)

model = st.session_state.get('personalized')
if model is None:
    st.info('Personalize or import a model to view gesture predictions.')
    st.stop()

st.subheader('Causal temporal playback')
tc1, tc2, tc3 = st.columns(3)
with tc1:
    use_ema = st.checkbox('Enable causal logit EMA', value=True)
    ema_alpha = st.slider('EMA alpha', 0.1, 1.0, 0.5, 0.05, disabled=not use_ema)
with tc2:
    min_conf = st.slider('Confidence abstention (max_prob)', 0.0, 0.95, 0.45, 0.05,
                         help='Set to 0.0 to disable abstention.')
with tc3:
    dwell_choice = st.radio('Minimum dwell (windows)', [1, 2], index=0, horizontal=True)
st.caption('Causal logit EMA and confidence abstention operate strictly on current and past windows (resets at recording start).')

try:
    start = time.perf_counter()
    result = predict_recording(model, recording)
    elapsed = (time.perf_counter() - start) * 1000
    labels = np.asarray(result['labels'])
    probabilities = np.asarray(result['probabilities'])
    predictor = ContinuousPredictor(
        model,
        smoothing_alpha=ema_alpha if use_ema else None,
        min_confidence=min_conf if min_conf > 0.0 else None,
        min_dwell=dwell_choice,
    )
    temporal = predictor.predict_recording(recording, reset=True)
    before = predict_recording(st.session_state.baseline, recording) if 'baseline' in st.session_state else None
except Exception as exc:
    st.error(f'Prediction failed: {exc}')
    st.stop()

st.caption(f'Elapsed preprocessing and inference for 39 windows: {elapsed:.1f} ms ({elapsed / 39:.2f} ms/window). This live measurement includes Python overhead and is not a batch-one benchmark.')
t_metrics = st.columns(4)
t_metrics[0].metric('Coverage', f'{temporal.coverage:.1%}')
t_metrics[1].metric('Abstained windows', f'{int(temporal.abstained.sum())} / {len(temporal.steps)}')
t_metrics[2].metric('Flip rate (causal)', f'{temporal.flip_rate:.1%}', delta=f'{(temporal.flip_rate - temporal.raw_flip_rate) * 100:+.1f} pp vs raw', delta_color='inverse')
t_metrics[3].metric('Majority gesture', f'{temporal.majority_label:02d}' if temporal.majority_label is not None else 'Abstained')

index = st.slider('Replay position', 0, 38, 0, format='Window %d')
step = temporal.steps[index]
cols = st.columns(3)
cols[0].metric('Gesture (causal)', 'Abstained' if step.abstained else f'{step.predicted_label:02d}')
cols[1].metric('Model confidence', f'{step.confidence:.1%}')
cols[2].metric('Recording time', f'{.5 + index * .1:.1f}–{.7 + index * .1:.1f} s')
prob_frame = pd.DataFrame({'Gesture': [f'{x:02d}' for x in range(1, 17)], 'Probability': step.probabilities}).set_index('Gesture')
st.bar_chart(prob_frame, height=220)

times = np.round(.6 + np.arange(39) * .1, 1)
trace_frame = pd.DataFrame({
    'Raw': temporal.raw_labels.astype(float),
    'Causal (emitted)': [float(lbl) if lbl is not None else np.nan for lbl in temporal.predicted_labels],
}, index=times)
trace_frame.index.name = 'Time (s)'
st.line_chart(trace_frame, height=180)
if temporal.abstained.any():
    abstained_times = [f'{.5 + i * .1:.1f}s' for i, flag in enumerate(temporal.abstained) if flag]
    st.caption('Abstained windows (omitted from Causal trace): ' + ', '.join(abstained_times))

conf_frame = pd.DataFrame({
    'Confidence (max_prob)': temporal.confidences,
    'Abstention threshold': np.full(39, min_conf, dtype=float),
}, index=times)
conf_frame.index.name = 'Time (s)'
st.line_chart(conf_frame, height=160)

if st.button('Play recorded predictions'):
    placeholder = st.empty()
    for i, s in enumerate(temporal.steps):
        label_str = 'Abstained' if s.abstained else f'Gesture **{s.predicted_label:02d}**'
        placeholder.markdown(f'**{.5 + i * .1:.1f}–{.7 + i * .1:.1f} s** · {label_str} · confidence **{s.confidence:.1%}** (raw {s.raw_label:02d})')
        time.sleep(.1)

if before is not None:
    st.subheader('Before and after personalization')
    baseline_labels = np.asarray(before['labels'])
    st.write(f'Predictions differ on {np.mean(labels != baseline_labels):.1%} of recording windows.')
    st.line_chart(pd.DataFrame({'Frozen encoder': baseline_labels, 'Personalized': labels}), height=160)

if truth is not None:
    st.subheader('Recording metrics')
    current = confusion_matrix(truth, labels)
    recall_den = current.sum(axis=1)
    precision_den = current.sum(axis=0)
    denom = recall_den + precision_den
    valid = denom > 0
    f1 = np.divide(2 * np.diag(current), denom, out=np.zeros(16, dtype=float), where=valid)
    m1, m2 = st.columns(2)
    m1.metric('Window accuracy', f'{np.mean(labels == truth):.1%}')
    m2.metric('Macro-F1, observed classes', f'{np.mean(f1[recall_den > 0]):.3f}')
    st.caption('Overlapping windows are dependent. A single recording is not an evaluation of generalization.')
    st.dataframe(pd.DataFrame(current, index=[f'True {i:02d}' for i in range(1,17)], columns=[f'Pred {i:02d}' for i in range(1,17)]), use_container_width=True)
