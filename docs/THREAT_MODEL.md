# Threat model

Scope: the phase-1 MVP used as a second factor in telephone or mobile banking. The system receives one utterance, a claimed user id, and returns accept or reject. Results quoted are from `docs/EVALUATION_REPORT.md`.

## Assets
- Voiceprints (192-dimensional embeddings) of enrolled customers.
- The decision itself (an accept opens a banking session).
- Model weights and thresholds (knowledge of them helps an attacker tune attacks).
- Enrolment and verification audio while in memory.

## Attackers
| Attacker | Capability |
|---|---|
| Casual impostor | own voice, knows the victim's account id |
| Mimic | trained to imitate the victim's voice |
| Replay attacker | has recordings of the victim (calls, social media) and a loudspeaker |
| Synthetic-speech attacker | has about one minute of the victim's speech and open-source TTS / voice-conversion tools |
| Channel attacker | plays any of the above into a phone line, so the audio is band-limited and codec-coded |
| Insider / data thief | reads the template database or the model files |

## Threats, controls and measured residual risk
| Threat | Control in the MVP | Measured (FA-EVAL-120) | Residual risk |
|---|---|---|---|
| Impostor with own voice | speaker engine, threshold at FAR 0.8% on validation | FAR 0.80% integrated | about 1 in 125 impostor attempts accepted; needs rate limiting and a second factor |
| Replay of victim recordings | liveness detector trained on simulated replays | replay accepted 21% (as generated), 28% over the phone (LCNN 'sa8') | high: replay is the weakest attack; physical replays were never seen; an unseen replay type is accepted 92% |
| Voice conversion | liveness detector | 3% accepted as generated; 27% over the phone | high over the phone |
| Cloned TTS | liveness detector | 0% as generated; 6% over the phone | moderate |
| Attack through the phone codec | phone-coded spoofs in training augmentation | one in five spoofs accepted over the phone | the main open risk; a stricter threshold lowers it to about 8% at FRR 17-25% |
| New, unseen synthesis method | none beyond training diversity | unseen VC EER 14.7%; unseen replay 30.3% | high; must be monitored and retrained |
| Template database theft | only embeddings stored, AES-256-GCM, user id authenticated | self-test: no plaintext vectors in the file; swapped rows rejected | key in a local file in the MVP; needs a key-management service; embeddings could still enable impersonation scoring if the key leaks |
| Audio retention | audio processed in memory only | storage inspection: no audio files or columns | logs or crash dumps in a deployment must be checked |
| Threshold / model probing | none | — | an attacker with many attempts can tune spoofs; requires attempt limits and monitoring |
| Denial of service by false rejects | — | FRR 15.1% (21% on simulated calls) | genuine customers on poor lines rejected often; needs a fallback path |

## Assumptions and gaps
- Noise, telephone channels and replay are simulated; real networks and loudspeakers may behave differently.
- Only one VC and one TTS family were used for training and testing.
- No liveness challenge (random phrase or prompt) is used; the system is text-independent, so a pre-recorded utterance of any content works for an attacker who passes the liveness check.
- Transport security, authentication of the calling application and audit logging are out of scope for the MVP.

## Recommendations
1. Add a challenge-response element (random digits or words) checked by speech recognition, so pre-recorded material is less useful.
2. Train and select the liveness detector on phone-coded audio; add more attack families, including recorded physical replays.
3. Keep voice biometrics as one factor among several for high-value operations; rate-limit attempts per account.
4. Move the template key to a key-management service; rotate keys; log access.
5. Monitor score distributions in production to detect new attack types.
