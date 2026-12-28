# System architecture (phase-1 MVP)

## Request flow

```
           enrolment (3+ utterances)                         verification (1 utterance + claimed id)
                      |                                                     |
               load / resample to 16 kHz mono                       load / resample to 16 kHz mono
                      |                                                     |
           ECAPA-TDNN embedding per utterance                 +-------------+--------------+
           (stage2v2, 192-d, L2-normalised)                   |                            |
                      |                              ECAPA-TDNN embedding          LCNN liveness score
              mean -> normalise -> template               cosine with the           (LFCC features, 4 s,
                      |                                   decrypted template         Persian fine-tuned)
     AES-256-GCM encrypt (user id as AAD)                         |                            |
                      |                                    score >= th_sv ?            score >= th_live ?
             SQLite templates table                               +-------------+--------------+
                                                                                |
                                                          AND -> accept / reject, reason,
                                                          speaker score, liveness score, user id,
                                                          timestamp, processing time
```

## Components (`vbd/`)
| Module | Role |
|---|---|
| `system.py` | `TemplateStore` (SQLite, encrypted vectors) and `VoiceAuth` (enrol, verify, verify_file) |
| `sv.py` | ECAPA-TDNN loading, batched embeddings, templates, trial scoring |
| `cm.py` | LCNN and RawNet2 models, liveness score = logit(bona fide) - logit(spoof) |
| `augment.py` | audio I/O, noise, reverberation, band-limit, codecs through FFmpeg |
| `fusion.py` | integrated AND decision and its thresholds (per rotation, from validation folds) |
| `demo/app.py` | Gradio demo: enrol, verify, storage view |

## Models and thresholds in the service
- Speaker engine: `checkpoints/sv/stage2v2/best.pt` (ECAPA-TDNN fine-tuned on 734 Persian Common Voice speakers with codec, noise and reverberation augmentation).
- Liveness: `checkpoints/cm/fa_lcnn_e15_g711/rot0/best.pt` (0.34 M parameters).
- Thresholds: rotation 0 of `results/reports/s7_fusion_lcnn_e15_g711_thresholds.csv` (speaker 0.284, liveness -0.158).
- Optional `cm_model="combo"`: LCNN + RawNet2 average of standardised scores. More accurate, but about 15 s per request on a 2-vCPU CPU, so GPU only.

## Data stored
One row per user: user id, vector dimension, encrypted vector (12-byte nonce + 768-byte ciphertext + 16-byte tag), number of enrolment utterances, created and updated time stamps. No audio is written anywhere; the key comes from `VBD_TEMPLATE_KEY` or a 0600 key file.

## Performance (2 vCPU, 1 PyTorch thread)
Request p50 0.46 s, p95 1.08 s. About 90% of the time is the speaker embedding; the LCNN takes about 41 ms.

## Deployment notes (outside the MVP)
- Wrap `VoiceAuth` in an HTTP service (e.g. FastAPI) behind the bank's authentication gateway; run one PyTorch thread per worker on small CPUs.
- Keep the template key in a key-management service.
- Use one threshold set for production, recomputed from all validation folds, and revalidate after any model update.
