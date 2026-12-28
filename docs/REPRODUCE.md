# Reproducing the results

All commands run on Google Colab with the project folder on Google Drive (`MyDrive/voice-biometrics-detection`). GPU steps need a T4; CPU steps run on any runtime. Times are for a free Colab T4 / 2-vCPU runtime. Every step writes its tables to `results/reports/` and logs to `logs/`; training runs checkpoint to `checkpoints/` every epoch and resume with the same command.

## 0. Runtime

```python
from google.colab import drive; drive.mount('/content/drive')
```
```bash
cd /content/drive/MyDrive/voice-biometrics-detection
python -m vbd.bootstrap        # ~10 min + MUSAN download: packages, Common Voice, MUSAN, RIRs, static ffmpeg, pool audio cache
```
For CPU-only scoring the light form is enough: `python -c "from vbd import bootstrap; bootstrap.main(with_noise=False, with_pool_cache=False)"` (~1 min).

Raw data were downloaded once into `data/raw/` (Common Voice 22 Persian shards from `fsicoli/common_voice_22_0`, ASVspoof 2019 LA parquet from `Bisher/ASVspoof_2019_LA`, MUSAN and RIRS_NOISES from openslr, a static FFmpeg build with AMR-NB in `tools/ffmpeg`). Since 2026-12-03 the ASVspoof parquet is no longer on Drive (storage cleanup); download it again before rerunning step 3 from scratch. The trained base detectors are kept, so steps 5-7 do not need it. The weights of `sv/stage2`, `stage2v3tel` and `stage3` were also deleted; their results stay in `results/`. MUSAN (11 GB) and the codec caches of the pool are not on Drive either: `vbd.bootstrap` downloads MUSAN from openslr to the Colab disk and checks its md5 (`0c472d4fc0c5141eca47ad1ffeb2a7df`, the copy used for all results); `vbd.codec_cache` rebuilds the caches on the Colab disk (about 10-15 min each) and copies them to Drive only with `VBD_CACHE_TO_DRIVE=1`.

## 1. Protocol (S1; CPU; already on Drive)

```python
from vbd import data
man = data.build_manifest()                  # data/manifests/cv22_fa_manifest.csv
spk, utt = data.select_eval(man)             # data/protocols/fa_eval120_speakers.csv, fa_eval120_utts.csv
pool = data.build_pool(man, spk.spk)         # data/manifests/fa_pool.csv
```
Fixed seed 20261116. Duplicate-identity exclusions: `data/protocols/pool_exclude_dup_suspects.csv`, `eval_dup_suspect_pairs.csv`.

## 2. Speaker engine (S3-S4)

Zero-shot baselines and the fine-tuned model are scored with the same condition builder:
```python
import torch, pandas as pd
from vbd import config as C, sv, conditions
utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv")
items, wavs = conditions.build(utt)                       # test conditions, cached in /content/work
enc = sv.load_encoder("ecapa")                            # zero-shot; for stage2v2 load its weights:
enc.mods.embedding_model.load_state_dict(torch.load(f"{C.CKPT}/sv/stage2v2/best.pt"))
conditions.evaluate(enc, utt, items, wavs, tag="s4_stage2v2_ecapa")
```
Fine-tuning (T4, about 1 h):
```bash
python -m vbd.codec_cache pool amr_nb && python -m vbd.codec_cache pool gsm_fr
python -m vbd.train_sv --name stage2v2 --epochs 12 --iters 400 --bs 64 \
  --exclude data/protocols/pool_exclude_dup_suspects.csv --codecs amr_nb,gsm_fr --p_codec 0.3 --p_mulaw 0.2 --resume
```
Stage 3 (negative result): `for k in 0 1 2 3 4; do python -m vbd.train_sv3 --base stage2v2 --name stage3 --rot $k; done`.

## 3. Liveness base models (S6a; T4)

```bash
python -m vbd.train_cm --model lcnn --epochs 30 --bs 64 --lr 3e-4 --resume       # ~1 h
python -m vbd.train_cm --model rawnet2 --epochs 20 --bs 32 --lr 1e-4 --resume    # ~50 min
python -m vbd.eval_cm                                                            # s6a_cm_*.csv
```

## 4. Persian spoof set (S5)

```bash
python -m vbd.spoof_replay                        # CPU, <1 min: 1,200 simulated replays
python -m vbd.spoof_gen vc_knn tts_mms_knn        # T4, ~15 min: 2,400 kNN-VC / MMS-TTS+kNN-VC clips (resumable)
python -m vbd.eval_spoof replay; python -m vbd.eval_spoof vc_knn; python -m vbd.eval_spoof tts_mms_knn   # before Persian training
```
kNN-VC and its WavLM weights are fetched with `torch.hub` from `bshall/knn-vc` on each new runtime.

## 5. Liveness on Persian spoofs (S6b; T4)

```bash
python -m vbd.train_cm_fa --model lcnn --tag lcnn_e15_g711 --codecs amr_nb,gsm_fr,g711a --epochs 15 --lr 3e-4 --p_noise 0.5
python -m vbd.train_cm_fa --model rawnet2 --tag rawnet2_e15_g711 --bs 32 --codecs amr_nb,gsm_fr,g711a --epochs 15 --lr 1e-4 --p_noise 0.5
for h in replay vc tts; do python -m vbd.train_cm_fa --model lcnn --tag lcnn_e10_loao_$h --hold $h --epochs 10 --lr 3e-4 --p_noise 0.5; done
```
The first run prepares and caches the training data (`/content/work/cmfa_*.pkl`, about 30 min on CPU). The LCNN + RawNet2 combination is built from the two score files (per-rotation standardisation on validation bona fide scores, equal-weight average; see `docs/PROGRESS.md`, 2026-11-29 19:35 UTC) and written to `results/scores/s6b_combo_lcnn_rawnet2_scores.csv.gz`.

Reported detector (three-model ensemble): train a second RawNet2 seed, then average the standardised scores 0.5 / 0.25 / 0.25 per rotation (validation bona fide statistics; method and selection in `docs/PROGRESS.md`, 2026-11-29 22:40 UTC):
```bash
python -m vbd.train_cm_fa --model rawnet2 --tag rawnet2_e15_g711_s2 --seed 2 --bs 32 --codecs amr_nb,gsm_fr,g711a --epochs 15 --lr 1e-4 --p_noise 0.5
```
The combined score file is `results/scores/s6b_ens_lcnn_half_rawnet2x2_scores.csv.gz`; its normalisation `results/reports/s7_ens3_lcnn_2rawnet2_norm.csv`.

## 6. Integrated system (S7; CPU)

```bash
python -m vbd.spoof_tel_sv                         # speaker scores of the phone versions of the spoofs (T4 or CPU)
python -m vbd.fusion lcnn_e15_g711                 # s7_fusion_lcnn_e15_g711*.csv
python -m vbd.fusion combo_lcnn_rawnet2
python -m vbd.fusion ens_lcnn_half_rawnet2x2           # reported system
python -m vbd.sv_rescore stage2v3tel; python -m vbd.fusion ens_lcnn_half_rawnet2x2 stage2v3tel   # other speaker model (negative result)
python -m vbd.det                                  # results/figures/det_*.png
```

## 7. Service, latency, demo (S8-S9; CPU)

```bash
VBD_CM=ens python -m vbd.latency 200 1             # 200 requests, 1 PyTorch thread; VBD_CM=lcnn|combo|ens
```
```python
import sys; sys.path.insert(0, '/content/drive/MyDrive/voice-biometrics-detection')
from demo.app import build; build().launch()       # inline in Colab
```

## 2026-12-27T10:58+00:00 — Demo and API
For the UI and private HTTP regression checks follow DEMO.md. Full training bootstrap is unnecessary for the demo.
