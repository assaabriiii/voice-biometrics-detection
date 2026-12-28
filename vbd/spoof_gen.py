"""S5b/S5c: bulk Persian spoofs for FA-EVAL-120 (probed first in vbd/spoof_probe.py).
  vc_knn      : 10 clips / speaker. kNN-VC converts a clip of ANOTHER speaker of the SAME fold (its 'adapt' clips) to the victim's voice.
  tts_mms_knn : 10 clips / speaker. facebook/mms-tts-fas reads a Common Voice sentence (25-70 chars), then kNN-VC converts it to the victim.
Victim matching set: up to 12 of the victim's 'adapt' clips (never enrolment or test clips). Speech of other folds is never used,
so every spoof belongs entirely to its victim's fold (needed for the 5-fold countermeasure training).
Output: FLAC 16 kHz in Drive data/spoof/<set>/ (resumable: existing files are skipped), index data/protocols/fa_spoof_<set>.csv
(columns as the replay index: spk, fold, attack, system, file, src_rel, sec, text), and data/spoof/<set>.tar at the end.
    python -m vbd.spoof_gen vc_knn tts_mms_knn
"""
import os, sys, time, subprocess, numpy as np, pandas as pd, torch, soundfile as sf
from . import config as C, augment as A

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PER_SPK, N_REF = 10, 12
TMP = f"{C.WORK}/spoofgen"


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(y, dst):
    """Write locally, then copy to Drive with retries (direct writes to the Drive mount failed once mid-file)."""
    import shutil
    tmp = f"{TMP}/out.flac"; sf.write(tmp, y, C.SR, subtype="PCM_16")
    for k in range(5):
        try:
            shutil.copyfile(tmp, dst + ".part"); os.replace(dst + ".part", dst); return
        except OSError as e:
            log("copy retry", k, e); time.sleep(5 * (k + 1))
    raise RuntimeError("could not write " + dst)


def main(sets):
    os.makedirs(TMP, exist_ok=True)
    utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv")
    man = pd.read_csv(f"{C.MANIFESTS}/cv22_fa_manifest.csv", usecols=["path", "sentence"])
    adapt = utt[(utt.role == "adapt") & utt.sec.between(3, 10)]
    ld = lambda rel: A.load(f"{C.CV_AUDIO}/{rel}")
    knn = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device=DEV); log("knn-vc loaded on", DEV)
    tok = tts = None
    if "tts_mms_knn" in sets:
        from transformers import VitsModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("facebook/mms-tts-fas"); tts = VitsModel.from_pretrained("facebook/mms-tts-fas").to(DEV).eval(); log("mms loaded")
    sents = man.sentence.dropna(); sents = sents[sents.str.len().between(25, 70)].drop_duplicates().reset_index(drop=True)

    def synth(text):
        ids = tok(text, return_tensors="pt").to(DEV)
        with torch.no_grad(): w = tts(**ids).waveform[0].float().cpu().numpy()
        if tts.config.sampling_rate != C.SR:
            import soxr; w = soxr.resample(w, tts.config.sampling_rate, C.SR)
        return A.peak_norm(w.astype(np.float32))

    def convert(x, matching):
        p = f"{TMP}/src.wav"; sf.write(p, x, C.SR)
        with torch.no_grad():
            y = knn.match(knn.get_features(p), matching, topk=4)
        return A.peak_norm(y.float().cpu().numpy().astype(np.float32))

    for name in sets:
        out = f"{C.ROOT}/data/spoof/{name}"; os.makedirs(out, exist_ok=True)
        idx_p = f"{C.PROTOCOLS}/fa_spoof_{name}.csv"
        rows = pd.read_csv(idx_p).to_dict("records") if os.path.exists(idx_p) else []
        done = {r["file"] for r in rows if os.path.exists(f"{out}/{r['file']}")}
        rows = [r for r in rows if r["file"] in done]
        rng = np.random.default_rng(C.SEED + (60 if name == "vc_knn" else 70)); t0 = time.time()
        for si, (spk, g) in enumerate(utt.groupby("spk")):
            fold = int(g.fold.iloc[0])
            # draw the random choices for every speaker (also skipped ones) so a resumed run makes the same choices
            pool = adapt[(adapt.fold == fold) & (adapt.spk != spk)]
            src = pool.sample(PER_SPK, random_state=int(rng.integers(1e9)))
            txt = sents.sample(PER_SPK, random_state=int(rng.integers(1e9))).tolist()
            ref = adapt[adapt.spk == spk].sample(min(N_REF, int((adapt.spk == spk).sum())), random_state=int(rng.integers(1e9)))
            files = [f"{spk}_{name}_{i:02d}.flac" for i in range(PER_SPK)]
            if all(f in done for f in files): continue
            ref_paths = []
            for i, r in enumerate(ref.rel):
                p = f"{TMP}/ref{i}.wav"; sf.write(p, ld(r), C.SR); ref_paths.append(p)
            feats = []
            with torch.no_grad():
                for rp in ref_paths:   # VAD can trim a near-silent clip to nothing: retry without VAD, else skip it
                    for vad in (7, 0):
                        try:
                            f_ = knn.get_features(rp, weights=knn.weighting, vad_trigger_level=vad)
                            if f_.shape[0] > 0: feats.append(f_); break
                        except RuntimeError:
                            continue
            matching = torch.concat(feats, dim=0).cpu()
            for i, f in enumerate(files):
                if f in done: continue
                y = None
                for attempt in range(6):   # a source/sentence that gives empty or non-finite audio is replaced by another one
                    if name == "vc_knn":
                        s = src.iloc[i] if attempt == 0 else pool.sample(1, random_state=1000 * si + 10 * i + attempt).iloc[0]
                        meta = dict(src_rel=s.rel, text="", src_spk=s.spk); x = ld(s.rel)
                    else:
                        t_ = txt[i] if attempt == 0 else sents.sample(1, random_state=1000 * si + 10 * i + attempt).iloc[0]
                        meta = dict(src_rel="mms-tts-fas", text=t_, src_spk="mms"); x = synth(t_)
                    try:
                        y = np.asarray(convert(x, matching), np.float32).reshape(-1)
                    except RuntimeError as e:
                        log("convert failed", spk, i, attempt, str(e)[:80]); y = None; continue
                    if len(y) > C.SR and np.isfinite(y).all(): break
                    log("bad output", spk, i, attempt, "len", len(y), "finite", bool(np.isfinite(y).all())); y = None
                if y is None: log("giving up on", spk, i); continue
                meta["replaced"] = attempt; save(y, f"{out}/{f}")
                rows.append(dict(spk=spk, fold=fold, attack="vc" if name == "vc_knn" else "tts", system=name, file=f, sec=len(y) / C.SR, **meta))
            pd.DataFrame(rows).to_csv(idx_p, index=False)
            el = time.time() - t0; log(name, "speaker", si + 1, "/ 120", "clips", len(rows), f"{el / 60:.1f} min")
        df = pd.DataFrame(rows); df.to_csv(idx_p, index=False)
        subprocess.run(f"tar -cf {C.ROOT}/data/spoof/{name}.tar -C {C.ROOT}/data/spoof {name}", shell=True, check=True)
        log(name, "clips", len(df), "speakers", df.spk.nunique(), "min/speaker", int(df.groupby("spk").size().min()), "hours", round(df.sec.sum() / 3600, 2))
        log(name.upper() + "_DONE")
    log("SPOOF_GEN_DONE")


if __name__ == "__main__":
    main(sys.argv[1:] or ["vc_knn", "tts_mms_knn"])
