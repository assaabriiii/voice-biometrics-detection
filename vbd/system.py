"""The MVP service logic: enrolment, verification, liveness check, decision. Storage holds ONLY the voiceprint vector,
encrypted at rest (AES-256-GCM).

    auth = VoiceAuth(store_path="demo/templates.sqlite")
    auth.enroll("user-1", [wav1, wav2, wav3])           # raw audio is used in memory and never written anywhere
    auth.verify("user-1", wav)                           # -> dict(decision, reason, sv_score, live_score, user_id, timestamp, ms)

Decision = AND rule of S7: accept only if the speaker score >= thr_sv AND the liveness score >= thr_live.
Defaults: speaker engine stage2v2; liveness cm_model="ens" = 0.5 x LCNN + 0.25 x RawNet2 (seed 0) + 0.25 x RawNet2 (seed 2), each
fine-tuned on Persian spoofs and standardised with validation bona fide statistics (results/reports/s7_ens3_lcnn_2rawnet2_norm.csv);
rotation `rot` (default 0) and its validation thresholds from results/reports/s7_fusion_ens_lcnn_half_rawnet2x2_thresholds.csv
(rule 'sa8'). Also cm_model="combo" (LCNN + RawNet2 seed 0, equal weights) and "lcnn" (LCNN alone). RawNet2 runs on CPU in about
0.13 s thanks to the FFT sinc filter in vbd/cm.py.
Key: environment variable VBD_TEMPLATE_KEY (64 hex chars) or a key file (default <store dir>/template.key, created with mode 0600).
"""
import os, sqlite3, time, datetime, secrets, numpy as np, pandas as pd, torch
from . import config as C, sv as SV, cm as CM, augment as A


def _load_key(key_path):
    k = os.environ.get("VBD_TEMPLATE_KEY")
    if k: return bytes.fromhex(k)
    if not os.path.exists(key_path):
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f: f.write(secrets.token_hex(32))
    return bytes.fromhex(open(key_path).read().strip())


class TemplateStore:
    """SQLite table user_id -> encrypted 192-d float32 unit vector (12-byte nonce + 768-byte ciphertext + 16-byte tag).
    The user id is authenticated data, so a ciphertext copied to another user's row fails to decrypt. No audio column exists."""
    def __init__(self, path, key_path=None):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.aes = AESGCM(_load_key(key_path or os.path.join(os.path.dirname(os.path.abspath(path)), "template.key")))
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS templates (user_id TEXT PRIMARY KEY, dim INTEGER, vec BLOB, n_utts INTEGER, created TEXT, updated TEXT)")
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(templates)")]
        if "enc" not in cols: self.db.execute("ALTER TABLE templates ADD COLUMN enc INTEGER DEFAULT 0")
        self.db.commit()

    def put(self, user_id, vec, n_utts):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        v = np.asarray(vec, np.float32); nonce = secrets.token_bytes(12)
        blob = nonce + self.aes.encrypt(nonce, v.tobytes(), user_id.encode())
        self.db.execute("INSERT INTO templates (user_id, dim, vec, n_utts, created, updated, enc) VALUES (?,?,?,?,?,?,1) "
                        "ON CONFLICT(user_id) DO UPDATE SET vec=excluded.vec, n_utts=excluded.n_utts, updated=excluded.updated, enc=1",
                        (user_id, len(v), blob, n_utts, now, now)); self.db.commit()

    def get(self, user_id):
        r = self.db.execute("SELECT vec, enc FROM templates WHERE user_id=?", (user_id,)).fetchone()
        if r is None: return None
        if not r[1]: return np.frombuffer(r[0], np.float32)          # legacy unencrypted row
        return np.frombuffer(self.aes.decrypt(r[0][:12], r[0][12:], user_id.encode()), np.float32)

    def users(self):
        return [r[0] for r in self.db.execute("SELECT user_id FROM templates ORDER BY user_id")]

    def delete(self, user_id):
        self.db.execute("DELETE FROM templates WHERE user_id=?", (user_id,)); self.db.commit()


def default_thresholds(rot=0, tag="combo_lcnn_rawnet2"):
    p = f"{C.REPORTS}/s7_fusion_{tag}_thresholds.csv"
    if not os.path.exists(p): return 0.284, 0.0
    t = pd.read_csv(p).set_index("rot").loc[rot]
    return float(t.th_sv), float(t.th_cm_sa8)


class VoiceAuth:
    def __init__(self, store_path, sv_ckpt=f"{C.CKPT}/sv/stage2v2/best.pt", cm_model="ens", rot=0,
                 cm_ckpt=None, thr_sv=None, thr_live=None, device="cpu", key_path=None):
        self.device = device
        self.enc = SV.load_encoder("ecapa", device=device)
        if sv_ckpt: self.enc.mods.embedding_model.load_state_dict(torch.load(sv_ckpt, map_location=device))
        self.enc.eval()
        self.cms, self.cm = [], None
        # (architecture, run tag, weight) per detector; scores are standardised with validation bona fide statistics, then weighted
        SETS = {"lcnn": ([("lcnn", "lcnn_e15_g711", 1.0)], None, "lcnn_e15_g711"),
                "combo": ([("lcnn", "lcnn_e15_g711", 0.5), ("rawnet2", "rawnet2_e15_g711", 0.5)], "s7_combo_norm.csv", "combo_lcnn_rawnet2"),
                "ens": ([("lcnn", "lcnn_e15_g711", 0.5), ("rawnet2", "rawnet2_e15_g711", 0.25), ("rawnet2", "rawnet2_e15_g711_s2", 0.25)],
                        "s7_ens3_lcnn_2rawnet2_norm.csv", "ens_lcnn_half_rawnet2x2")}
        members, norm_file, thr_tag = SETS[cm_model]
        norm = pd.read_csv(f"{C.REPORTS}/{norm_file}").set_index("rot").loc[rot] if norm_file else None
        for arch, tag, w in members:
            ck = cm_ckpt if (cm_ckpt and len(members) == 1) else f"{C.CKPT}/cm/fa_{tag}/rot{rot}/best.pt"
            m = CM.build(arch).to(device); m.load_state_dict(torch.load(ck, map_location=device)); m.eval()
            if norm is None: mu, sd = 0.0, 1.0
            elif cm_model == "combo": mu, sd = float(norm[f"{arch}_mean"]), float(norm[f"{arch}_std"])
            else: mu, sd = float(norm[f"{tag}_mean"]), float(norm[f"{tag}_std"])
            self.cms.append((m, (mu, sd), w))
        self.cm = self.cms[0][0]
        d_sv, d_live = default_thresholds(rot, thr_tag)
        self.thr_sv = d_sv if thr_sv is None else thr_sv; self.thr_live = d_live if thr_live is None else thr_live
        self.store = TemplateStore(store_path, key_path)

    def _embed(self, wavs):
        return SV.embed(self.enc, [np.asarray(w, np.float32) for w in wavs])

    def enroll(self, user_id, wavs):
        v = self._embed(wavs).mean(0); v /= np.linalg.norm(v)
        self.store.put(user_id, v, len(wavs))
        return dict(user_id=user_id, n_utts=len(wavs), dim=len(v))

    def verify(self, user_id, wav):
        t0 = time.perf_counter()
        tpl = self.store.get(user_id)
        if tpl is None:
            return dict(decision="reject", reason="unknown user", user_id=user_id, sv_score=None, live_score=None,
                        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), ms=1000 * (time.perf_counter() - t0))
        wav = np.asarray(wav, np.float32)
        sv_score = float(self._embed([wav])[0] @ tpl)
        with torch.no_grad():
            live = float(sum(w * (CM.score(m, [wav], device=self.device)[0] - mu) / sd for m, (mu, sd), w in self.cms)) if self.cms else None
        ok_sv = sv_score >= self.thr_sv; ok_live = True if live is None else live >= self.thr_live
        reason = "ok" if (ok_sv and ok_live) else ("liveness check failed" if not ok_live else "speaker mismatch")
        return dict(decision="accept" if (ok_sv and ok_live) else "reject", reason=reason, user_id=user_id, sv_score=sv_score, live_score=live,
                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), ms=1000 * (time.perf_counter() - t0))

    def verify_file(self, user_id, path):
        """Same as verify() but timed from reading the audio file."""
        t0 = time.perf_counter(); out = self.verify(user_id, A.load(path)); out["ms"] = 1000 * (time.perf_counter() - t0)
        return out
