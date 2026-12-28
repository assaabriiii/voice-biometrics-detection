"""Demo UI (S9): enrolment, verification with liveness check, and a view of what is stored.
Run inside Colab (CPU is enough):
    import sys; sys.path.insert(0, '/content/drive/MyDrive/voice-biometrics-detection')
    from demo.app import build; build().launch()          # rendered inline through the Colab proxy, no public link
The decision is the S7 AND rule with the validation thresholds of rotation 0 (vbd.system.default_thresholds)."""
import os, sqlite3, numpy as np, pandas as pd
from vbd import config as C, augment as A
from vbd.system import VoiceAuth

STORE = f"{C.ROOT}/demo/store/templates.sqlite"
_auth = None


def auth():
    global _auth
    if _auth is None: _auth = VoiceAuth(STORE, device="cpu")
    return _auth


def _wav(x):
    """gradio audio value -> float32 mono 16 kHz. Accepts a file path or (sr, ndarray)."""
    if x is None: return None
    if isinstance(x, str): return A.load(x)
    sr, y = x; y = np.asarray(y, np.float32)
    if y.ndim > 1: y = y.mean(1)
    if np.abs(y).max() > 1.5: y = y / 32768.0
    if sr != C.SR:
        import soxr; y = soxr.resample(y, sr, C.SR)
    return y.astype(np.float32)


def enroll(user_id, files, mic):
    if not user_id: return "Enter a user id."
    wavs = [A.load(f.name if hasattr(f, "name") else f) for f in (files or [])]
    if mic is not None: wavs.append(_wav(mic))
    wavs = [w for w in wavs if w is not None and len(w) > C.SR]
    if len(wavs) < 3: return f"Need at least 3 recordings longer than 1 s (got {len(wavs)})."
    r = auth().enroll(user_id.strip(), wavs)
    return f"Enrolled '{r['user_id']}' from {r['n_utts']} recordings ({r['dim']}-d voiceprint, stored encrypted). Audio was not saved."


def verify(user_id, file, mic):
    w = _wav(file) if file is not None else _wav(mic)
    if w is None: return "Provide a recording.", None
    a = auth(); r = a.verify(user_id.strip(), w)
    tab = pd.DataFrame([
        dict(item="decision", value=r["decision"].upper()), dict(item="reason", value=r["reason"]),
        dict(item="speaker score", value=None if r["sv_score"] is None else f"{r['sv_score']:.3f}  (threshold {a.thr_sv:.3f})"),
        dict(item="liveness score", value=None if r["live_score"] is None else f"{r['live_score']:.2f}  (threshold {a.thr_live:.2f})"),
        dict(item="response time", value=f"{r['ms']:.0f} ms"), dict(item="timestamp", value=r["timestamp"])])
    return ("ACCEPTED" if r["decision"] == "accept" else "REJECTED") + f" — {r['reason']}", tab


def storage():
    if not os.path.exists(STORE): return pd.DataFrame(), "Store is empty."
    db = sqlite3.connect(STORE)
    df = pd.read_sql("SELECT user_id, dim, length(vec) AS stored_bytes, enc AS encrypted, n_utts, created, updated FROM templates ORDER BY user_id", db)
    files = sorted(os.listdir(os.path.dirname(STORE)))
    return df, f"Files in the store directory: {files}. Each row holds one encrypted 192-d vector; there is no audio column."


def build():
    import gradio as gr
    with gr.Blocks(title="Persian voice biometrics MVP") as ui:
        gr.Markdown("## Persian voice verification with liveness check (MVP)\nEnrol a user, then verify. A request is accepted only if the voice matches **and** the liveness detector accepts it.")
        with gr.Tab("Enrol"):
            u1 = gr.Textbox(label="User id"); f1 = gr.File(label="3 or more recordings", file_count="multiple")
            m1 = gr.Audio(sources=["microphone"], type="numpy", label="or add a microphone recording")
            o1 = gr.Textbox(label="Result"); gr.Button("Enrol").click(enroll, [u1, f1, m1], o1)
        with gr.Tab("Verify"):
            u2 = gr.Textbox(label="Claimed user id"); f2 = gr.Audio(sources=["upload"], type="filepath", label="Recording")
            m2 = gr.Audio(sources=["microphone"], type="numpy", label="or record")
            o2 = gr.Textbox(label="Decision"); t2 = gr.Dataframe(label="Details")
            gr.Button("Verify").click(verify, [u2, f2, m2], [o2, t2])
        with gr.Tab("Storage"):
            t3 = gr.Dataframe(label="templates table"); o3 = gr.Textbox(label="Inspection")
            gr.Button("Inspect store").click(storage, None, [t3, o3])
    return ui
