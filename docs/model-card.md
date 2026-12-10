# Model card

## Model and intended use

MyoE is an original E CNN for research on personalization of recorded surface EMG. A source-pretrained encoder is adapted with labeled target calibration examples, followed by a separately fitted linear classifier. It predicts 16 gesture classes. It is not a medical device, diagnostic tool, prosthetic controller or validated live interface.

The bundled `v0.3.0` default source checkpoint (`source-rms_wl32-2101.npz`) is the seed-2101, 20,000-update Session 1 `rms_wl32` source encoder (32 input channels, 9,504 encoder parameters) trained on the 18-person FC2 pool using standard cross-entropy pretraining. Its original Torch checkpoint SHA-256 is `373c67eaa47ca87959c8d0c09335bcff3628504be6dbcd0058563dffdb8bf1d5`, its encoder state digest is `e69200c093fe5e8c6deafeff482d5e7e110a2278f6cdd993b74edb8c1a8b9019`, and the packaged `source-rms_wl32-2101.npz` SHA-256 is `ff3505eb70507e9f89f0c7c07047edf05ac75485d3f72495b3d8503004c35607`. The legacy `v0.1.0`/`v0.2.0` 16-channel `rms16` source checkpoint (`source-2101.npz`, original SHA-256 `b14dcd6b09fb7bbf322ce36290c69522bebc73eb2b8233ea5576fd61a3ccc1ad`, encoder state digest `46efd84b1f06befb2e2c9ffa66dc37977cbb6d6a8e57e62d951ae99c88204178`, packaged SHA-256 `1cc9a0afec84abebd0e0b9526c5d521ccbf382e98a5997722a8b6c81404477df`) is retained for backward compatibility (`load_pretrained(feature_set="rms16")`). Neither source checkpoint contains a target head or target recordings.

## Evaluation evidence

- **`v0.3.0` `rms_wl32` multi-seed evaluation (seeds 2101–2103, 18 locked Session 1 sources → 25 source-disjoint targets, Standard `T=2000`)**:
  - **GRABMyo Session 1**: 3-seed mean macro-F1 **`0.6686`** (1-shot, `+0.0240` vs. `rms16` `0.6447`; `20/25` participants `> +0.01`, `2/25` `< -0.01`) and **`0.7753`** (3-shot, `+0.0277` vs. `rms16` `0.7476`; `20/25` `> +0.01`, `2/25` `< -0.01`).
  - **GRABMyo Session 2 (cross-session consistency check)**: 3-seed mean macro-F1 **`0.7053`** (1-shot, `+0.0207` vs. `rms16` `0.6846`; `17/25` `> +0.01`, `3/25` `< -0.01`) and **`0.8019`** (3-shot, `+0.0233` vs. `rms16` `0.7786`; `17/25` `> +0.01`, `1/25` `< -0.01`). **Caveat**: Session 2 consists of the same 25 previously examined target participants on another recording day and is cross-session consistency evidence, NOT an untouched independent cohort.
  - Seed-2101 Fast mode (`T=1000`) on Session 2 achieved `0.7079` (1-shot) and `0.8008` (3-shot), remaining `+0.0255` / `+0.0223` above the `rms16` Standard baseline. All evaluated cells were 100% finite and L-BFGS-B converged.
  - An exploratory Cross-Subject SupCon pretraining study on `rms_wl32` produced a clean negative result relative to standard CE pretraining and was not adopted.

GRABMyo Session 1 exploratory Study 2 evaluated 25 people disjoint from the 18-person source pool. E macro-F1 was 0.6447 and 0.7476 at calibration budgets one and three, averaging the specified draws and three seeds. Matching A/C comparisons favored E under the exploratory protocol.

A prospective Session 2 A/C/E replication evaluated the same 25 targets on a different recording day using the original source encoders. E averaged 0.6846 and 0.7786 macro-F1 at budgets one and three. Each of the four prespecified E−A and E−C adjusted 98.75% interval lower bounds exceeded +0.01. These results support the specified within-cohort cross-session comparisons. They do not establish performance in a newly recruited cohort, different devices, electrode layouts or patients. Both studies aggregate three source seeds and calibration draws, so the means are not estimates for the seed-2101 checkpoint alone.

The E-V2 exploratory benchmark evaluated an E model trained on a **12-person** source pool, using six disjoint source-validation participants and two calibration trials. It informs architecture selection but does not directly measure the 18-person release checkpoint. See [benchmarks.md](benchmarks.md).

An exploratory GRABMyo Session 1 evaluation of optional `mode="fast"` (`truncated_1000`: 1,000 updates on the same 2,000-step warmup-plus-cosine schedule) compared against `mode="standard"` (2,000 updates) across the 25 source-disjoint Session 1 targets found:

- **1-shot calibration (recommended for Fast mode)**: all-seeds mean macro-F1 delta `-0.0019` (`0/25` participants `< -0.01`, worst `-0.0069`); seed-2101 all-draws mean delta `-0.0023` (`1/25` `< -0.01`); 100% stable; ~1.72×–1.93× faster adaptation.
- **3-shot calibration (optional/caveated)**: all-seeds mean macro-F1 delta `-0.0059` (`7/25` participants `< -0.01`, worst `-0.0142`; seed-2101 `4/25` `< -0.01`, worst `-0.0186`). `Standard` (`T=2000`) remains the default and recommended setting for multi-repetition calibration.

These exploratory Session 1 comparisons are distinct from synthetic CPU software timings and do not establish performance on a newly recruited population or live prosthetic control.

Exploratory GRABMyo Session 1 evaluations of v0.2.0 post-processing and diagnostics:

- **Causal logit EMA (`alpha=0.5`)**: +0.027 (1-shot) / +0.029 (3-shot) macro-F1 and flip-rate reduction from 20.8%→11.3% (1-shot) and 16.6%→8.8% (3-shot), with 100 ms median (500–600 ms P90) *algorithmic* step-response lag on synthetic A→B concatenations. Synthetic concatenation lag is not natural physiological transition validation.
- **Confidence abstention (`max_prob >= 0.45`)**: 80.0% global / 49.2% min-class coverage at 73.7% selective accuracy (1-shot) and 87.4% / 64.5% coverage at 81.0% selective accuracy (3-shot) for `standard` (similar for `fast`). Softmax confidence remains a heuristic score, not calibrated clinical probability.
- **Signal & calibration quality diagnostics**: calibrated on 2,800 GRABMyo Session 1 recordings with 0.00% clean false-positive rate (detecting 100% 1-ch/2-ch dropout, 98.8% 10× spike, and 88.4%/92.8% rail clipping on synthetic fault injections). Checks are strictly diagnostic and do not modify signals or fallback automatically.

## Limits

The data came from healthy volunteers with 16 forearm channels and fixed gesture and repetition protocols. Overlapping calibration windows are not independent recordings. Individual performance varied. A softmax score is a model output, not established probability calibration or clinical certainty. The model and replay have not been evaluated in a clinical setting, with prosthetic devices, or as a live control loop. A separately frozen evaluation on genuinely new participants would support stronger independent-population claims.

Source data were GRABMyo v1.1.0. The official PhysioNet page specifies Creative Commons Attribution 4.0. See [NOTICE.md](../NOTICE.md) for citations and distribution boundaries.
