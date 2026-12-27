# Progress log — Persian voice biometrics + spoof detection MVP

Newest entries at the bottom. Plan and rules: `PROJECT_FLOW.md`.

## 2026-11-16 — S0: setup, understanding, flow

**Done**
- Read the proposal (phase 1: feasibility + MVP, 6 months / 700 person-hours, 10 acceptance criteria).
- Connected to Colab through the Colab MCP. Runtime: Tesla T4 (15 GB), 2 vCPU, 12 GB RAM, Python 3.13, torch 2.14.1+cu130, torchaudio 2.11.0, ffmpeg present, sox absent.
- Mounted Google Drive, created the project tree at `MyDrive/voice-biometrics-detection/` (about 107 GB free on Drive).
- Checked dataset/model availability from Colab without downloading:
  - OK: `speechbrain/spkrec-ecapa-voxceleb`, `speechbrain/spkrec-xvect-voxceleb`, `fsicoli/common_voice_22_0` (fa: 3.1 GB), `hezarai/common-voice-13-fa`, `Bisher/ASVspoof_2019_LA` (7.5 GB parquet), MUSAN (openslr, 11.1 GB), RIRS_NOISES (openslr, 1.3 GB), `rhasspy/piper-voices` (6 fa_IR voices), `facebook/mms-tts-fas`, `myshell-ai/OpenVoiceV2`, `Plachta/Seed-VC`, `coqui/XTTS-v2`.
  - Not OK: ASVspoof 2019 LA.zip / PA.zip on Edinburgh DataShare answered HTTP 403 to a HEAD request; `Mahdih/ShEMO` does not exist on the Hub; `mozilla-foundation/common_voice_*` repos are empty shells (2 files).
- Analysed Common Voice 22 Persian metadata (TSVs only):
  - Audio available in shards: train 29,789 clips / 194 spk / 31.6 h; dev 10,676 / 985 / 12.6 h; test 10,676 / 2,818 / 14.6 h; other 34,503 / 859 / 34.7 h. Total 85,644 clips, 93.6 h, 4,247 speakers.
  - `validated.tsv` lists 338,056 clips but only 51,141 of them have audio in this mirror (train/dev/test).
  - Speakers with >= 5 / 10 / 20 / 30 / 50 / 100 / 200 clips: 1,802 / 786 / 386 / 268 / 187 / 115 / 61. Median speaker has 4 clips.
  - Among the 268 speakers with >= 30 clips: gender 147 male, 37 female, 84 unlabelled; accent label missing for 246.
  - No speaker repeats a sentence (0 repeated speaker-sentence pairs); only 3 sentences are spoken by >= 20 speakers.
  - Session proxy (clip-ID gap > 20,000): 129 of the 268 have >= 2 clusters, 84 have >= 3.
  - Speakers overlap between `other` and train/dev/test (96 / 143 / 370), so splits must be rebuilt by speaker.

**Decisions**
- Evaluation set FA-EVAL-120 is built from Common Voice fa instead of self-recorded speakers; full substitution table in `PROJECT_FLOW.md` section 3.
- Text-dependent mode cannot be measured with this data; criteria 1-3 are reported in text-independent mode and labelled as a proxy.
- Accent stratification (6 x 20) is not possible; gender balance will be below the proposal's 40% and the real ratio is reported.

**Open items**
- ASVspoof 2019 PA source (403 on the official host).
- Which open-source voice-cloning TTS / VC handles Persian acceptably — to be tested in S5.

**Next**: S1 — download Common Voice fa audio, build manifests, select FA-EVAL-120, folds and trial lists.


## 2026-11-16 — S1: data and protocol

**Done**
- Downloaded Common Voice 22 fa shards (train/dev/test/other, 2.3 GB) to `data/raw/cv22_fa/` and extracted 85,644 mp3 clips (32 kHz) to the Colab disk. RIRS_NOISES (1.3 GB) downloaded and extracted. MUSAN (11.1 GB) download from openslr runs at about 3.7 MB/s.
- Code package on Drive: `vbd/config.py`, `metrics.py` (EER, FAR/FRR, threshold at target FAR, speaker bootstrap), `data.py` (manifest, selection, folds, pool), `augment.py` (noise at set SNR, reverb, band-limit, codecs via ffmpeg, batched codec, fast mu-law telephone approximation), `sv.py` (embeddings, trial scoring, summaries, operating point).
- Built **FA-EVAL-120** (`data/protocols/fa_eval120_speakers.csv`, `fa_eval120_utts.csv`), seed 20261116:
  - Eligible clips: 3-12 s. Candidates: speakers with >= 30 eligible clips. Labelled female speakers taken first, then speakers with >= 2 session-proxy clusters.
  - 120 speakers: 67 male, 32 female, 21 unlabelled gender (female share 27%, below the proposal's 40%).
  - 5 folds x 24 speakers, each with 6-7 female / 13-14 male / 4-5 unlabelled.
  - Per speaker: 5 enrolment clips (earliest, mean 4.9 s each) and 15 test clips (mean 4.5 s), assigned 5 clean / 5 noisy / 5 telephone.
  - 86 of 120 speakers have all test clips from a later session-proxy cluster than enrolment; for the other 34 the test clips are simply later clips of the same cluster.
  - 511 of the 1,800 test clips are >= 5 s (relevant to criterion 5).
  - Remaining 29,584 clips of these speakers are marked `adapt` (min 10, median 89, max 3,446 per speaker).
- Built the fine-tuning pool (`data/manifests/fa_pool.csv`): 826 speakers disjoint from FA-EVAL-120, 24,356 clips, 26.9 h (>= 8 clips per speaker; gender 278 M / 42 F / 506 unlabelled).

**Problems**
- System ffmpeg on Colab has no AMR-NB encoder. A static ffmpeg build (johnvansickle.com, 7.0.2) with `libopencore_amrnb` was downloaded after explicit user approval and stored in `tools/ffmpeg`; `augment.codec("amr_nb")` uses it.
- Per-clip ffmpeg calls are slow on 2 vCPUs: about 6.6 min per codec for 1,800 clips. `augment.codec_batch` (one ffmpeg round-trip per 30 min of audio) was written to replace it; not yet used in a run.

## 2026-11-16 — S3a: zero-shot baselines (pretrained models, no Persian data)

Setup: enrolment = mean of 5 clip embeddings (original wideband audio); every test clip scored by cosine against all 24 templates of its fold; 1,800 genuine and 41,400 impostor trials per condition. Codec conditions: all 15 test clips per speaker passed through 300-3400 Hz band-limit + codec (enrolment stays wideband). **Text-independent**, short utterances. 95% CI = bootstrap over speakers.

| Model | Condition | EER % | 95% CI | fold mean +/- std |
|---|---|---|---|---|
| ECAPA-TDNN (VoxCeleb) | original audio | 4.22 | 2.92-5.62 | 4.18 +/- 1.25 |
| ECAPA-TDNN | G.711 A-law | 9.11 | 7.56-10.87 | 9.08 +/- 1.71 |
| ECAPA-TDNN | GSM-FR | 12.50 | 10.61-14.89 | 12.54 +/- 0.68 |
| ECAPA-TDNN | Opus 12 kbps narrowband | 9.56 | 8.08-11.47 | 9.23 +/- 1.62 |
| x-vector (VoxCeleb) | original audio | 13.83 | 11.11-16.60 | 13.69 +/- 1.48 |
| x-vector | G.711 A-law | 29.44 | 26.40-32.05 | 29.25 +/- 3.17 |
| x-vector | GSM-FR | 31.11 | 28.08-33.70 | 30.66 +/- 4.24 |
| x-vector | Opus 12 kbps narrowband | 25.95 | 23.58-28.81 | 25.95 +/- 1.11 |

Operating point (threshold from the validation fold at FAR = 0.8%, applied to the test fold, original audio, pooled over 5 rotations):
- ECAPA: FAR 0.92%, FRR 10.06%.
- x-vector: FAR 0.77%, FRR 39.33%.

**Reading**
- ECAPA without any Persian data is already near the committed text-dependent target on clean audio (EER 4.22% vs <= 4%, FRR 10.06% vs <= 10%) even though this is the harder text-independent task. It is not yet a pass.
- Telephone codecs are the gap: 9-12.5% EER against the committed <= 7%. Wideband enrolment against narrowband test is a strong mismatch; this is what stage-2/3 fine-tuning with telephone augmentation and score normalisation must fix.
- x-vector is far behind and stays as the baseline row only.
- Not yet measured: noise at SNR = 10 dB, AMR-NB, the mixed clean/noisy/telephone main condition, the >= 5 s condition.
- Not yet checked: whether some Common Voice client IDs belong to the same person (would create false "impostor" trials).

Files: `results/scores/s3_zeroshot_{ecapa,xvector}_codecs.csv.gz`, `results/reports/s3_zeroshot_*_summary.csv`, `features/s3_zeroshot_*_emb.npz`.

**Next**: generate the remaining test conditions (noise at 10 dB, AMR-NB, mixed main condition, >= 5 s) and run both baselines on all of them.


## 2026-11-16 — S2 / S3b: test conditions, duplicate-identity check, full baseline

**Done**
- MUSAN downloaded (11.1 GB, on Drive) and extracted. Every 5th MUSAN/RIR file (sorted order) is reserved for the evaluation conditions; any later training augmentation must not use those files.
- AMR-NB condition generated with the batched codec path: 213 s for 1,800 clips (band-limit + codec), against about 400 s per codec with per-clip calls. Batched vs per-clip GSM-FR waveforms correlate 0.95 on average (min 0.86); the difference comes from codec frame alignment.
- `vbd/conditions.py` written: builds all test conditions deterministically and evaluates an encoder on all of them:
  - `main15` = 5 clean + 5 noisy (MUSAN noise / babble / music, SNR 5-20 dB) + 5 simulated telephone (light noise at 15-30 dB, 300-3400 Hz, AMR-NB) per speaker: 1,800 genuine and 41,400 impostor trials;
  - `clean`, `noisy`, `tel`: the three groups on their own (600 / 13,800 trials each);
  - `snr10`: clean clips with noise or babble at exactly 10 dB;
  - `gsm_fr`, `amr_nb`, `g711a`, `opus_nb`: clean clips through band-limit and codec;
  - `ti5s`: clean clips extended to >= 5 s by appending another clean clip of the same speaker.
  The condition audio is cached on the Colab disk (`/content/work/eval_conditions.pkl`).
- Duplicate-identity check on FA-EVAL-120 with zero-shot ECAPA templates: 7 speaker-ID pairs have template cosine > 0.6 and 48 pairs > 0.5, while the median genuine trial score is 0.61. Top pairs: S00353/S02732 (0.788), S01500/S01155 (0.763), S03824/S00070 (0.693), S01688/S00310 (0.671), S00485/S03253 (0.662). These are probably the same person under two Common Voice client IDs. All ten top pairs fall in different folds, so they create no false impostor trials (trials are within a fold), but they could leak a test speaker into another fold's adaptation data in later stages. To be handled before any adaptation; the same check between FA-EVAL-120 and the fine-tuning pool is still to do.

### Full-condition baseline (pretrained models, no Persian data; text-independent; EER %, 95% speaker-bootstrap CI)

Tables: `results/reports/s3_zeroshot_ecapa_summary.csv`, `s3_zeroshot_xvector_summary.csv`.

| Condition | ECAPA-TDNN | 95% CI | x-vector | 95% CI |
|---|---|---|---|---|
| clean | 3.83 | 2.67-5.58 | 13.69 | 11.33-16.67 |
| ti5s (>= 5 s) | 3.04 | 1.84-4.48 | 13.00 | 9.83-16.67 |
| noisy (SNR 5-20 dB) | 8.67 | 7.20-10.33 | 23.83 | 20.49-28.16 |
| snr10 | 9.30 | 7.66-10.67 | 24.83 | 22.17-28.50 |
| gsm_fr | 12.13 | 10.00-14.33 | 31.17 | 28.17-34.04 |
| amr_nb | 10.66 | 8.41-12.66 | 27.83 | 24.83-30.42 |
| g711a | 8.67 | 7.00-10.83 | 30.20 | 27.00-33.16 |
| opus_nb | 9.34 | 7.81-11.51 | 25.83 | 23.33-28.50 |
| tel (simulated call) | 13.00 | 10.83-15.33 | 33.31 | 30.67-35.53 |
| **main15** | **9.67** | 8.50-11.11 | **26.55** | 24.72-28.45 |

Operating points on `main15` (threshold from the validation fold, applied to the test fold, pooled over the 5 rotations; `s3_zeroshot_*_operating_points.csv`):

| Model | Target FAR | FAR % | FRR % |
|---|---|---|---|
| ECAPA-TDNN | 0.8% | 0.84 | 29.11 |
| ECAPA-TDNN | 0.1% | 0.13 | 44.94 |
| x-vector | 0.8% | 0.86 | 65.50 |
| x-vector | 0.1% | 0.13 | 79.17 |

**Reading**
- Against the acceptance criteria: clean EER 3.83% meets the <= 4% target on the point estimate (CI up to 5.6%); the >= 5 s condition (3.04%) meets <= 6%; every noise and telephone condition misses <= 7%; FAR is held at 0.84% (target <= 1%) but FRR is 29.1% (target <= 10%).
- The gap is channel mismatch: wideband enrolment against narrowband, codec-degraded or noisy test audio. The simulated telephone call (noise + AMR-NB) is the hardest condition at 13% EER.
- x-vector is two to three times worse everywhere and is kept only as the baseline row; ECAPA-TDNN is the model to adapt.

**Next (S4)**: Persian fine-tuning of ECAPA-TDNN on the speaker-disjoint pool (AAM-Softmax, noise / reverberation / codec augmentation), after screening the pool for duplicate identities of evaluation speakers.

## 2026-12-27 — Final technical publication

Published the Persian report and defense for the full laboratory evaluation, plus selected tables for speaker adaptation, spoof detection, fusion and timing. See the [release overview](../README.md). The earlier entries are the baseline record. Two false-rejection criteria were missed, and evaluation with live volunteers and an eight-core CPU remains outstanding.
