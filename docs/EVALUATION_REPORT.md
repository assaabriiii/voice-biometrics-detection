# Evaluation report: Persian voice biometrics with liveness detection (phase-1 MVP)

Status of this report: 2026-11-30 (updated with the three-detector ensemble). Every number below is taken from a result table in `results/reports/` or a log in `logs/`; the file is named next to each table. The running history with all intermediate results is `docs/PROGRESS.md`; the requirement-by-requirement status is `docs/REQUIREMENTS.md`.

## 1. Summary

The MVP verifies a Persian speaker from a short utterance over a simulated telephone-banking channel and rejects spoofed audio. Two engines are combined with an AND rule: an ECAPA-TDNN speaker engine fine-tuned on Persian Common Voice, and a liveness detector (weighted ensemble of one LCNN and two RawNet2 models) fine-tuned on a 3,600-clip Persian spoof set (simulated replay, voice conversion, cloned text-to-speech). Everything was built from public data and software simulation; no voice was recorded.

| # | Acceptance criterion | Target | Result | Status |
|---|---|---|---|---|
| 1 | FAR | <= 1% | 0.80% integrated (0.82% speaker engine) | met |
| 2 | FRR, speaker engine | <= 10% | 10.22% (95% CI 7.4-13.6) | missed by 0.22 points |
| 3 | EER, clean (text-independent proxy for text-dependent) | <= 4% | 2.50% | met |
| 4 | EER, telephone codecs and noise | <= 7% each | 3.50-5.83% | met (point estimates) |
| 5 | EER, test speech >= 5 s | <= 6% | 2.00% | met |
| 6 | Liveness EER, 3,600 Persian spoofs vs 1,800 bona fide | <= 10% | **5.33%** (ensemble); 7.06% (LCNN alone) | met (stretch 5% nearly) |
| 7 | Integrated spoof acceptance | <= 10% | **8.44%** (CI 7.2-9.8) | met as defined; 20.4% for spoofs played over the phone |
| 8 | Integrated FRR | <= 12% | **12.39%** (CI 9.4-15.8); 15.11% with the LCNN alone | missed by 0.39 (target inside the CI) |
| 9 | Response time, p95 | <= 2 s on 8-core CPU | 1.22 s on 2 vCPU (ensemble service) | very likely met (no 8-core run) |
| 10 | Template storage | vectors only | AES-256-GCM encrypted vectors only | met |

Main findings:
1. A VoxCeleb-trained ECAPA-TDNN transfers well to Persian on wideband audio, but telephone codecs roughly triple its error. Fine-tuning on Persian speech with real-codec augmentation closes most of that gap (simulated-call EER 13.0% -> 5.7%).
2. Detectors trained only on English ASVspoof data do not detect Persian replay or voice conversion (EER 36-46%). Fine-tuning on Persian spoofs inside the 5-fold protocol brings the pooled EER to 7.1% (LCNN) and 5.3% (LCNN + two RawNet2). A 125x CPU speed-up of RawNet2 (its sinc filter computed with FFTs) makes the ensemble usable on a CPU.
3. An attack type missing from training is not detected: an unseen replay attack is accepted 92% of the time.
4. Spoofs played through a phone codec are much harder: one in five passes the reported system. Blocking them with a stricter threshold costs about ten points of FRR. This is the most important open risk for telephone banking.
5. The integrated FRR target is missed by 0.39 points. The speaker engine alone already rejects 10.22% (16.8% on simulated calls), so the liveness check may add only 1.8 points; it adds 2.2. A telephone-weighted retraining of the speaker engine did not help.

## 2. Scope and what was substituted

The proposal planned 120 recorded speakers in 3 sessions, real phone calls, physical replays with 3 devices and a live volunteer demo. The project rule was that nothing is recorded. Every recorded element was replaced:

| Proposal | Used here | Consequence |
|---|---|---|
| 120 recorded speakers, 6 accents x 20, >= 40% each gender, 3 sessions | FA-EVAL-120: 120 Common Voice 22 Persian speakers (67 M / 32 F / 21 unlabelled); session proxy from clip IDs | no accent stratification; 27% female; true session gap unknown |
| fixed passphrase (text-dependent) | text-independent short utterances | criterion 3 measured in the harder text-independent mode |
| natural noise (50-65 dBA) | MUSAN noise, babble and music; simulated rooms | simulated noise |
| real mobile call (AMR-NB over an operator network) | 300-3400 Hz band-limit + real codecs via FFmpeg (G.711, GSM-FR, AMR-NB, Opus) | no packet loss, handset variety or network effects |
| physical replay with 3 devices | software replay: loudspeaker model, room impulse response, ambient noise, microphone high-pass; 3 device profiles | not a physical replay |
| TTS and VC of the same speakers | kNN-VC voice conversion; MMS Persian TTS converted with kNN-VC | one VC and one TTS system |
| ASVspoof 2019 LA + PA | LA only (PA host returned HTTP 403) | replay detection learnt only from the simulated Persian replays |
| live demo with 5 volunteers | demo UI built and tested with held-out public speakers | no live session |

## 3. Data

| Data | Content | Role |
|---|---|---|
| Common Voice 22 Persian (mirror `fsicoli/common_voice_22_0`) | 85,644 clips, 93.6 h, 4,247 speakers | evaluation speakers and Persian fine-tuning |
| Fine-tuning pool | 826 speakers disjoint from FA-EVAL-120, 24,356 clips, 26.9 h; 32 duplicate-identity suspects removed, 734 used for training, 60 held out for development | speaker engine fine-tuning |
| ASVspoof 2019 LA (mirror `Bisher/ASVspoof_2019_LA`) | train / dev / eval splits, attacks A01-A19 | base training of the liveness detectors |
| MUSAN, RIRS_NOISES (openslr) | noise, music, speech; simulated room responses; every 5th file reserved for evaluation | augmentation and test conditions |
| Persian spoof set (generated) | 1,200 replay + 1,200 VC + 1,200 cloned TTS = 3,600 clips, 10 per speaker per type | liveness training and evaluation |

Common Voice limits found by analysis: no speaker repeats a sentence; gender missing for many speakers and accent for about 92%; no session time stamps; the same person can appear under two client IDs. The last point was screened with a template-cosine rule (> 0.5): 5 evaluation-evaluation pairs (in different folds) and 32 pool speakers resembling evaluation speakers (removed from training). Files: `data/protocols/eval_dup_suspect_pairs.csv`, `pool_exclude_dup_suspects.csv`.

## 4. Evaluation protocol (FA-EVAL-120)

- 120 speakers in 5 speaker-disjoint folds of 24 (6-7 F / 13-14 M / 4-5 unlabelled each).
- Per speaker: 5 enrolment clips (earliest; mean 4.89 s) and 15 test clips (mean 4.48 s), split 5 clean / 5 noisy / 5 simulated call. For 86 of 120 speakers all test clips come from a later session proxy.
- Trials within each fold: every test clip against all 24 templates: 1,800 genuine and 41,400 impostor trials (`main15`).
- Rotation k: fold k is the test fold, fold k+1 the validation fold, the other three are for adaptation and training. Every speaker is a test speaker once; results are pooled over the 5 test folds.
- Thresholds and model choices are fixed on the validation fold only and applied unchanged to the test fold.
- 95% confidence intervals: bootstrap over speakers (500-1,000 resamples). Fold mean and standard deviation also reported in the tables.
- Controlled conditions (from the clean clips): noise at exactly 10 dB, GSM-FR, AMR-NB, G.711 A-law, Opus 12 kbit/s, and a >= 5 s condition.
- Spoof evaluation: each spoof is scored against its victim's template; spoofs of a fold are used only in that fold's role (training, validation or test).

## 5. Speaker verification

### 5.1 Models
- Baselines: SpeechBrain x-vector and ECAPA-TDNN pretrained on VoxCeleb1+2, used without change.
- Fine-tuned model `stage2v2`: ECAPA-TDNN, AAM-Softmax (margin 0.2, scale 30), 734 pool speakers, 12 epochs x 400 iterations, batch 64, 3 s crops, backbone lr 3e-5 and head lr 2e-3 with a cosine schedule, first epoch head only. Augmentation: reverberation 25%, MUSAN noise/music/babble 60%, real AMR-NB / GSM-FR copies 30%, mu-law 8 kHz 20%.
- Template: mean of the 5 normalised enrolment embeddings; score: cosine.

### 5.2 Results (EER %, 95% CI; `results/reports/s3_zeroshot_*_summary.csv`, `s4_stage2v2_ecapa_summary.csv`)

| Condition | x-vector zero-shot | ECAPA zero-shot | ECAPA stage2v2 |
|---|---|---|---|
| clean | 13.69 | 3.83 | **2.50** (1.66-3.35) |
| >= 5 s | 13.00 | 3.04 | **2.00** (1.25-2.83) |
| noise 10 dB | 24.83 | 9.30 | **3.50** (2.66-4.34) |
| G.711 | 30.20 | 8.67 | **4.48** (3.33-5.50) |
| Opus | 25.83 | 9.34 | **4.50** (3.52-6.17) |
| AMR-NB | 27.83 | 10.66 | **4.83** (3.68-6.31) |
| GSM-FR | 31.17 | 12.13 | **5.83** (4.33-7.19) |
| simulated call | 33.31 | 13.00 | **5.67** (4.33-7.67) |
| main15 | 26.55 | 9.67 | **4.11** (3.06-5.05) |

Operating point on main15, threshold from the validation fold (`s4_stage2v2_ecapa_operating_points.csv`):

| Target FAR | FAR (95% CI) | FRR (95% CI) |
|---|---|---|
| 0.8% | 0.82% (0.66-0.98) | 10.22% (7.44-13.56); clean 5.33, noisy 8.50, call 16.83 |
| 0.1% | 0.13% | 23.06% |

Zero-shot ECAPA had FRR 29.11% at the same operating point. DET curves: `results/figures/det_sv_main15.png`, `det_sv_conditions.png`.

### 5.3 What did not help (all logged as negative results)
- Per-rotation adaptation of the last layers on the 72 adaptation speakers (stage 3): FRR 10.17% vs 10.22%.
- Score normalisation (AS-norm, cohort of 766 pool speakers, top-100/300): FRR 11.4-11.6% vs 11.1% on the stage-2 model.
- Multi-condition enrolment (wideband + coded copies) and separate thresholds for wideband and telephone tests: FRR 10.9-14.6%.
These were compared on test folds and none was adopted.

## 6. Liveness detection

### 6.1 Base training on ASVspoof 2019 LA (`results/reports/s6a_cm_asvspoof2019la.csv`)

| Model | Parameters | Dev EER | Eval EER (13 unseen attacks) | Worst attacks |
|---|---|---|---|---|
| LFCC-LCNN | 0.34 M | 0.58% | 6.47% | A17 10.3%, A18 26.3% |
| RawNet2 | 17.6 M | 1.38% | 7.54% | A17 12.9%, A18 30.8% |

At the ASVspoof threshold, these models rejected 6.0% (LCNN) and 13.0% (RawNet2) of genuine clean Persian speech and up to 22.8% on GSM-FR: a language and recording mismatch.

### 6.2 Persian spoofs before Persian training (`s5_*_zeroshot.csv`)

| Spoof set (1,200 each) | Passes speaker engine | LCNN EER | Passes both (LCNN) |
|---|---|---|---|
| replay | 84.6% | 39.2% | 79.7% |
| voice conversion | 89.3% | 35.7% | 63.4% |
| cloned TTS | 89.0% | 15.7% | 28.3% |

All three attacks keep the victim's identity (genuine clips pass 94%).

### 6.3 Fine-tuning on Persian spoofs (`results/reports/s6b_*`)
Inside the 5-fold protocol: train on the 3 adaptation folds (30 bona fide and 30 spoof clips per speaker), choose the epoch and fix the threshold on the validation fold, score the test fold. Augmentation identical for both classes: real AMR-NB, GSM-FR and G.711 copies, mu-law, MUSAN noise. Configuration chosen on validation EER (6 vs 15 epochs; with or without G.711).

| Test (pooled test folds) | LCNN | RawNet2 | LCNN + RawNet2 (average of standardised scores) |
|---|---|---|---|
| mean validation EER (selection) | 6.79 | 10.44 | 5.26 |
| **all spoofs vs bona fide, criterion 6** | 7.06 | 11.33 | 5.39 |
| replay / VC / TTS | 11.83 / 3.67 / 0.33 | 12.93 / 13.90 / 6.00 | 8.57 / 4.24 / 0.76 |
| spoofs over AMR-NB phone vs bona fide calls | 13.00 | 13.03 | 9.17 |
| bona fide rejected: clean / noisy / call / G.711 / GSM-FR | 4.3 / 9.3 / 7.7 / 14.8 / 15.0 | 11.3 / 13.7 / 7.8 / 11.3 / 13.5 | 2.2 / 6.8 / 6.5 / 8.3 / 9.5 |

Reported detector: 0.5 x LCNN + 0.25 x RawNet2 (seed 0) + 0.25 x RawNet2 (seed 2), standardised scores (`results/scores/s6b_ens_lcnn_half_rawnet2x2_scores.csv.gz`). Chosen on validation (mean EER 5.00, vs 5.26 for LCNN + RawNet2 and 5.78 for an equal-weight three-model average; LCNN-only ensembles 6.56-7.24). Test: criterion 6 EER **5.33%**; replay / VC / TTS 8.57 / 4.00 / 0.67; spoofs over the phone 9.14; bona fide rejected clean 2.3, noisy 7.3, call 6.3, G.711 8.3, GSM-FR 8.5 (`results/reports/s6b_ens_lcnn_half_rawnet2x2_*.csv`).

DET curves per attack (LCNN): `results/figures/det_cm_attacks.png`.

### 6.4 Unseen attacks (leave-one-attack-out, LCNN; `s6b_lcnn_e10_loao_*_summary.csv`)

| Held-out attack | EER on it | Accepted at threshold | Same attack when seen in training |
|---|---|---|---|
| replay | 30.33% | 92.0% | 11.83% |
| voice conversion | 14.67% | 20.8% | 3.67% |
| cloned TTS | 2.93% | 0.6% | 0.33% |

Cloned TTS remains detectable because its last stage is the same kNN-VC vocoder as the VC attack. A replay attack that was never seen is essentially not detected. Every attack family a deployment must resist has to be represented in training.

## 7. Integrated system

Decision: accept only if the speaker score passes its threshold (FAR 0.8% on validation impostors) AND the liveness score passes its threshold (lowest value with integrated spoof acceptance <= 8% on the validation fold, rule 'sa8'). Per-rotation thresholds: `results/reports/s7_fusion_<tag>_thresholds.csv`. Test trials: 1,800 genuine, 41,400 impostor, 3,600 spoofs (against the victim's template), plus the same spoofs played over the AMR-NB phone chain.

| Detector, rule | FAR | FRR (95% CI) | FRR clean / noisy / call | Spoof acceptance (95% CI) | Over the phone |
|---|---|---|---|---|---|
| none (speaker engine only) | 0.82 | 10.22 (7.4-13.6) | 5.3 / 8.5 / 16.8 | 88.47 | 74.56 |
| LCNN, sa8 | 0.80 | 15.11 (11.8-18.8) | 8.8 / 15.2 / 21.3 | 7.97 (6.8-9.2) | 20.39 |
| LCNN, sa8p (phone spoofs also <= 8% on validation) | 0.71 | 24.61 (20.4-28.9) | 11.7 / 33.0 / 29.2 | 2.81 | 8.11 |
| LCNN + RawNet2, sa8 | 0.80 | 12.56 (9.5-16.0) | 6.8 / 11.5 / 19.3 | 8.50 | 19.22 |
| LCNN + RawNet2, sa8p | 0.79 | 17.28 (13.8-21.3) | 9.3 / 19.8 / 22.7 | 3.22 | 8.58 |
| **ensemble, sa8 (reported, CPU service)** | **0.80** | **12.39 (9.4-15.8)** | 6.5 / 11.5 / 19.2 | **8.44 (7.2-9.8)** | **20.36** |
| ensemble, sa8p | 0.79 | 18.17 | 9.8 / 22.0 / 22.7 | 2.94 | 8.39 |

Files: `s7_fusion_lcnn_e15_g711.csv`, `s7_fusion_combo_lcnn_rawnet2.csv`, `s7_fusion_ens_lcnn_half_rawnet2x2.csv`. Linear score fusion (weighted sum, one threshold) was worse (FRR 22.9-25.9%) and not adopted.

Reading:
- Criterion 7 is met on the spoofs as generated; criterion 8 is missed by 0.39 points with the ensemble (12.39%, CI 9.4-15.8). The 8% margin of rule 'sa8' was fixed before the test results and was not changed afterwards.
- A telephone-weighted retraining of the speaker engine (`stage2v3tel`) was worse on development speakers (score 1.88 vs 1.85) and on test (integrated FRR 13.2 vs 12.6 with LCNN + RawNet2) and was not adopted.
- Played over the phone, about one spoof in five passes. A threshold that also bounds phone spoofs costs 5-10 points of FRR. The detector's separation of phone-coded spoofs from phone-coded genuine speech (EER 9-13%) is the limiting factor.

## 8. Response time and storage

`vbd/latency.py`: the full service (encrypted store, speaker engine, liveness), 200 requests with clips <= 5 s, timed from reading the file to the decision, on a Colab CPU runtime (2 vCPU).

| Configuration | p50 | p95 | Share under 2 s | File |
|---|---|---|---|---|
| LCNN, 1 PyTorch thread | 0.46 s | **1.08 s** | 99.0% | `s8_latency_final_cpu2core_1thread.csv` |
| LCNN, 2 threads | 1.65 s | 3.61 s | 68.5% | `s8_latency_final_cpu2core_2thread_run2.csv` |
| LCNN + RawNet2 (conv1d sinc), 1 thread | 15.3 s | 16.4 s | 0% | `s8_latency_final_cpu2core_1thread_combo.csv` |
| LCNN + RawNet2 (FFT sinc), 1 thread | 0.51 s | 0.96 s | 100% | `s8_latency_final_cpu2core_1thread_combo_fft.csv` |
| **ensemble (FFT sinc), 1 thread** | **0.62 s** | **1.22 s** | 99.5% | `s8_latency_final_cpu2core_1thread_ens_fft.csv` |

The speaker embedding takes about 90% of the LCNN service's time; the LCNN itself 41 ms. On Colab's 2 vCPUs a second thread doubles the latency. RawNet2's 1,024-tap sinc convolution took 15.7 s per clip through PyTorch's CPU `conv1d`; computed with FFTs (identical output, maximum difference 9e-8) the whole RawNet2 takes 0.13 s. Criterion 9 asks for an 8-core CPU; the 2-vCPU result is strong evidence but not a measurement on the specified hardware.

Storage (`vbd/system.py`): one SQLite table holding, per user, a 192-dimensional vector encrypted with AES-256-GCM (random nonce, user id as authenticated data; 796 bytes per row) and timestamps. A self-test confirmed exact round trips, no plaintext vector bytes in the file, and that a ciphertext copied to another user's row fails authentication. Enrolment audio is used in memory and never written. The demo keeps the key in a 0600 key file next to the database; a deployment must use a key store.

## 9. Demo

Historical Gradio prototype. The delivered FastAPI demo passed Chromium tests (DEMO.md). `demo/app.py` (Gradio, inside Colab): enrolment from 3 or more recordings or the microphone, verification showing the decision, both scores with their thresholds and the response time, and a storage view. Tested by calling its functions: a genuine clip was accepted (speaker 0.302 vs 0.284, liveness 10.7 vs -0.16), another speaker was rejected (speaker mismatch), and a voice-conversion spoof that passed the speaker check was rejected by the liveness check (-7.37). The UI has not yet been run in front of a user.

## 10. Limits and threats to validity

- Text-independent short utterances only; no text-dependent measurement.
- Simulated noise, telephone chains and replay; no real calls, handsets or loudspeakers.
- One voice-conversion system and one TTS system (both ending in kNN-VC); other generators may behave differently.
- 27% female speakers; no accent information; Common Voice speakers read prompted sentences.
- Duplicate identities are screened by a heuristic; remaining duplicates would make results slightly optimistic.
- Several speaker-engine decision variants (section 5.3) were compared on test folds; none was adopted, and the reported model does not depend on them.
- The integrated thresholds are per rotation; a deployment needs one threshold set from all validation data.
- Response time measured on 2 vCPUs, not on the specified 8-core machine.

## 11. Recommendations for the next phase

1. Telephone robustness of the speaker engine (the main cause of the FRR gap): more Persian speakers with telephone augmentation, or a larger backbone.
2. Close the last 0.4 points of integrated FRR on the speaker side (more training speakers, larger backbone, multi-utterance verification); the detector side is close to its limit.
3. Phone-matched liveness training and model selection, so phone-played spoofs are bounded without a large FRR cost.
4. More attack families in training (physical replay recordings, several TTS and VC systems), since unseen attack types are not detected.
5. Real telephone recordings and a live volunteer session before any operational pilot.

## 2026-12-27T10:58+00:00 — Demo and API
Public-data rehearsal: see DEMO.md and results/reports/s9_public_demo.csv. Keep separate from the main five-fold estimates.
