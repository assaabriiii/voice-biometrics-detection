# Persian voice verification demo

Open notebooks/Voice_Demo.ipynb from the project folder in a private Google Colab CPU runtime. Run all and approve Drive. The notebook reads selected clips from the existing archives, downloads the ECAPA base model if necessary, and serves the interface inside Colab. No recording or public tunnel is needed.

1. Choose a speaker and press ثبت سه نمونه مرجع. This registers three different clips. Repeating this step refreshes that sample ID.
2. Select صدای واقعی and press بررسی هویت و زنده‌بودن. Both scores must reach the displayed thresholds. The scores are not probabilities.
3. Repeat with G.711, another speaker, replay, conversion and synthetic speech. Rejection can result from either test. A rejected spoof does not by itself prove the detector caught it.
4. Use بررسی رکوردها to inspect metadata. Encrypted vectors, temporary key and public sample files stay on the Colab disk. Stop with srv.terminate() and discard the runtime when finished.

## Private API
Loopback port 8065. The notebook generates the x-demo-token header value per session. Never print it or share the iframe URL. Multipart POST /enroll uses user_id and three to five files under files. POST /verify takes user_id and file. GET /storage returns metadata only. See demo/upload_check.py for executable examples using public clips. The sample routes are for demonstrations only. This is a single-operator MVP without production access controls.

## Scripted rehearsal
First five sorted fold-0 speakers, fixed rotation-0 thresholds. Three clean and two G.711 trials per person, all ordered impostor pairs and one example per attack family per identity. No volunteer session or physical playback. The sample is too small to replace five-fold estimates.

25/25 genuine accepted, 1/20 impostors accepted, 5/5 replays, 5/5 VC and 5/5 TTS rejected. Local HTTP p95 1547 ms including sample preparation, 59/60 under two seconds. Five encrypted 796-byte records. See results/reports/s9_public_demo.csv.

For regression tests use a fresh server. Run python -m demo.check first, then python -m demo.upload_check. For UI checks install playwright and run python -m playwright install --with-deps chromium before python -m demo.browser_check. These tests write demo results and screenshots. Archive prior results before rerunning.
