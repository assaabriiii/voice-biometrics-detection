"""S6b: fine-tune a countermeasure (LCNN / RawNet2, initialised from the ASVspoof 2019 LA model) on Persian spoofs inside FA-EVAL-120.
Rotation k (vbd.data.rotation): train on the 3 adaptation folds, select the epoch and fix the threshold on the validation fold,
score the test fold. Every speaker is a test speaker once, so pooled test scores cover 3,600 spoofs and all bona fide test conditions.
Training data per speaker: 30 bona fide 'adapt' clips (never enrolment/test clips) and its 30 spoofs (10 replay, 10 vc_knn, 10 tts_mms_knn).
Augmentation is identical for both classes: original / AMR-NB copy / GSM-FR copy / mu-law 8 kHz, plus MUSAN training noise.
--hold <attack> leaves one attack type out of training AND validation (leave-one-attack-out); it is still scored on the test fold.
    python -m vbd.train_cm_fa --model lcnn --tag lcnn_all
    python -m vbd.train_cm_fa --model lcnn --tag lcnn_loao_vc --hold vc
Checkpoints: checkpoints/cm/fa_<tag>/rot<k>/{best,last}.pt (every epoch); a finished rotation is skipped on re-run.
Outputs: results/scores/s6b_<tag>_scores.csv.gz (val + test scores, for fusion), results/reports/s6b_<tag>_*.csv."""
import argparse, json, math, os, pickle, time
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from . import config as C, augment as A, cm as CM, metrics as M, conditions as CD
from .data import rotation
from .train_sv import noise_files, make_noise

PREP = f"{C.WORK}/cmfa_prep.pkl"; SETS = ["replay", "vc_knn", "tts_mms_knn"]; N_BONA = 30; MAXLEN = 8 * C.SR
MAIN = ["clean", "noisy", "tel"]
i16 = lambda x: (np.clip(np.asarray(x, np.float32)[:MAXLEN], -1, 1) * 32767).astype(np.int16)
f32 = lambda x: x.astype(np.float32) / 32767.0


def spoof_dir(name):
    w = f"{C.WORK}/spoof/{name}"
    if os.path.isdir(w) and os.listdir(w): return w
    d = f"{C.ROOT}/data/spoof/{name}"
    if os.path.isdir(d) and len(os.listdir(d)) >= 1200: return d
    os.makedirs(f"{C.WORK}/spoof", exist_ok=True); os.system(f"tar -xf {C.ROOT}/data/spoof/{name}.tar -C {C.WORK}/spoof"); return w


def _cached(path, fn):
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    v = fn(); pickle.dump(v, open(path + ".part", "wb"), protocol=4); os.replace(path + ".part", path); return v


def prepare(log, codecs=("amr_nb", "gsm_fr")):
    """Built piece by piece in int16 (12 GB RAM limit); every piece is cached on the Colab disk so a restart skips it."""
    import gc
    utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv")
    def conds():
        ci, cw = CD.build(utt); ci = ci.reset_index(drop=True); arr = [i16(cw[k]) for k in ci.key]; del cw; gc.collect()
        return ci, arr
    ci, carr = _cached(f"{C.WORK}/cmfa_cond.pkl", conds); gc.collect(); log("bona fide test conditions", len(ci))
    def clips():
        rng = np.random.default_rng(C.SEED + 80)
        ad = utt[(utt.role == "adapt") & utt.sec.between(3, 10)]
        bona = pd.concat([g.sample(min(N_BONA, len(g)), random_state=int(rng.integers(1e9))) for _, g in ad.groupby("spk")])
        with ThreadPoolExecutor(4) as ex: waves = list(ex.map(lambda r: i16(A.load(f"{C.CV_AUDIO}/{r}")), bona.rel))
        rows = [("bona|" + p, s, int(f), "bonafide", 1) for p, s, f in zip(bona.path, bona.spk, bona.fold)]
        for s in SETS:
            ix = pd.read_csv(f"{C.PROTOCOLS}/fa_spoof_{s}.csv"); d = spoof_dir(s)
            for r in ix.itertuples():
                waves.append(i16(sf.read(f"{d}/{r.file}", dtype="float32")[0])); rows.append((f"{s}|{r.file}", r.spk, int(r.fold), r.attack, 0))
        return pd.DataFrame(rows, columns=["key", "spk", "fold", "attack", "label"]), waves
    items, orig = _cached(f"{C.WORK}/cmfa_clips.pkl", clips); log("clips", len(items), items.attack.value_counts().to_dict())
    data = dict(items=items, orig=orig, cond_items=ci, cond=carr)
    for c in sorted(set(codecs) | {"amr_nb"}):
        def tel(c=c):
            y = A.codec_batch([A.bandlimit(f32(w)) for w in orig], c); out = [i16(w) for w in y]; del y; gc.collect(); return out
        data[c] = _cached(f"{C.WORK}/cmfa_{c}.pkl", tel); gc.collect(); log("codec copy", c)
    return data


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, data, idx, p_noise=0.3, codecs=("amr_nb", "gsm_fr")):
        self.d, self.idx, self.p_noise, self.bank, self.rng = data, np.asarray(idx), p_noise, None, None
        self.variants = list(codecs) + ["mulaw"]
        self.lab = data["items"].label.values

    def __len__(self): return len(self.idx)

    def __getitem__(self, j):
        if self.rng is None:
            self.rng = np.random.default_rng((os.getpid() * 7919 + int(time.time() * 1000)) % 2 ** 32); self.bank = noise_files("train")
        i, rng = int(self.idx[j]), self.rng
        src = "orig" if rng.random() < 0.4 else self.variants[int(rng.integers(len(self.variants)))]
        x = CM.fix_len(f32(self.d["orig" if src == "mulaw" else src][i]), rng=rng)
        if src == "mulaw": x = A.mulaw_8k(x)
        if self.bank["noise"] and rng.random() < self.p_noise:
            nz, snr = make_noise(self.bank, len(x), rng); x = A.add_noise(x, nz, max(snr, 5.0), rng)
        return torch.from_numpy(np.ascontiguousarray(A.peak_norm(x), dtype=np.float32)), int(self.lab[i])


@torch.no_grad()
def score(model, arrs, bs=128):
    model.eval(); out = []
    for i in range(0, len(arrs), bs):
        x = torch.from_numpy(np.stack([CM.fix_len(f32(a)) for a in arrs[i:i + bs]])).cuda()
        with torch.autocast("cuda"): lg = model(x).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fold_scores(model, data, fold, hold=None):
    """All bona fide test-condition items and all spoofs (original and over AMR-NB phone) of one fold."""
    ci = data["cond_items"]; b = ci.index[ci.fold == fold].values
    it = data["items"]; s = it.index[(it.fold == fold) & (it.label == 0)].values
    rows = pd.concat([
        pd.DataFrame(dict(key=ci.key.values[b], spk=ci.spk.values[b], fold=fold, kind="bonafide", cond=ci.cond.values[b], label=1,
                          score=score(model, [data["cond"][i] for i in b]))),
        pd.DataFrame(dict(key=it.key.values[s], spk=it.spk.values[s], fold=fold, kind=it.attack.values[s], cond="orig", label=0,
                          score=score(model, [data["orig"][i] for i in s]))),
        pd.DataFrame(dict(key=it.key.values[s], spk=it.spk.values[s], fold=fold, kind=it.attack.values[s], cond="tel_amr", label=0,
                          score=score(model, [data["amr_nb"][i] for i in s])))], ignore_index=True)
    return rows


def val_eer(df, hold=None):
    b = df[(df.kind == "bonafide") & df.cond.isin(MAIN)].score.values
    s = df[(df.kind != "bonafide") & (df.cond == "orig") & (df.kind != hold)].score.values
    return M.eer(b, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lcnn"); ap.add_argument("--tag", default="lcnn_all"); ap.add_argument("--hold", default=None)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--p_noise", type=float, default=0.3); ap.add_argument("--codecs", default="amr_nb,gsm_fr"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); base = f"{C.CKPT}/cm/fa_{a.tag}"; os.makedirs(base, exist_ok=True)
    def log(**kw):
        kw["t"] = time.strftime("%H:%M:%S"); print(json.dumps(kw), flush=True); open(f"{base}/log.jsonl", "a").write(json.dumps(kw) + "\n")
    codecs = tuple(a.codecs.split(",")); data = prepare(lambda *m: log(event="prep", msg=" ".join(map(str, m))), codecs); it = data["items"]
    allrows = []
    for k in range(5):
        r = rotation(k); out = f"{base}/rot{k}"; os.makedirs(out, exist_ok=True)
        if os.path.exists(f"{out}/scores.csv.gz"):
            allrows.append(pd.read_csv(f"{out}/scores.csv.gz")); log(event="skip_done", rot=k); continue
        torch.manual_seed(C.SEED + k + 1000 * a.seed)
        model = CM.build(a.model).cuda(); model.load_state_dict(torch.load(f"{C.CKPT}/cm/{a.model}_asv19la/best.pt", map_location="cuda"))
        tr = it.index[it.fold.isin(r["adapt"]) & (it.attack != a.hold)].values; lab = it.label.values[tr]
        w = np.where(lab == 1, 0.5 / (lab == 1).mean(), 0.5 / (lab == 0).mean())
        ds = TrainSet(data, tr, p_noise=a.p_noise, codecs=codecs); sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), num_samples=len(tr), replacement=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=2, drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4); total = a.epochs * len(dl)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 50) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        scaler = torch.amp.GradScaler("cuda"); v0 = fold_scores(model, data, r["val"]); best = val_eer(v0, a.hold)[0]; best_ep = -1
        torch.save(model.state_dict(), f"{out}/best.pt"); log(event="init", rot=k, val_eer=100 * best, n_train=len(tr), args=vars(a))
        for ep in range(a.epochs):
            model.train(); t0 = time.time(); ls = []
            for x, y in dl:
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.autocast("cuda"): loss = F.cross_entropy(model(x).float(), y)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); ls.append(loss.item())
            e = val_eer(fold_scores(model, data, r["val"]), a.hold)[0]
            log(event="epoch", rot=k, epoch=ep, loss=float(np.mean(ls)), val_eer=100 * e, sec=round(time.time() - t0))
            torch.save(model.state_dict(), f"{out}/last.pt")
            if e < best: best, best_ep = e, ep; torch.save(model.state_dict(), f"{out}/best.pt.tmp"); os.replace(f"{out}/best.pt.tmp", f"{out}/best.pt")
        model.load_state_dict(torch.load(f"{out}/best.pt", map_location="cuda"))
        v = fold_scores(model, data, r["val"]); e, thr = val_eer(v, a.hold); t = fold_scores(model, data, r["test"])
        rows = pd.concat([v.assign(split="val"), t.assign(split="test")], ignore_index=True).assign(rot=k, thr=thr, tag=a.tag, hold=a.hold or "")
        rows.to_csv(f"{out}/scores.csv.gz", index=False); allrows.append(rows)
        log(event="rot_done", rot=k, best_epoch=best_ep, val_eer=100 * e, thr=float(thr))
    S = pd.concat(allrows, ignore_index=True); S.to_csv(f"{C.SCORES}/s6b_{a.tag}_scores.csv.gz", index=False)
    report(S, a.tag, a.hold); log(event="done")


def report(S, tag, hold):
    T = S[S.split == "test"]; bmain = T[(T.kind == "bonafide") & T.cond.isin(MAIN)]
    out = []
    def add(name, b, s):
        b, s = b.reset_index(drop=True), s.reset_index(drop=True)
        out.append(dict(tag=tag, hold=hold or "", test=name, n_bona=len(b), n_spoof=len(s), eer=100 * M.eer(b.score.values, s.score.values)[0],
                        spoof_accept_at_val_thr=100 * float(np.mean(s.score >= s.thr)), bona_reject_at_val_thr=100 * float(np.mean(b.score < b.thr))))
    sp = T[T.kind != "bonafide"]
    add("all spoofs (orig) vs bona fide main15  [criterion 6]", bmain, sp[sp.cond == "orig"])
    for at in ["replay", "vc", "tts"]:
        add(f"{at} (orig) vs bona fide main15", bmain, sp[(sp.cond == "orig") & (sp.kind == at)])
        add(f"{at} over AMR-NB phone vs bona fide tel", T[(T.kind == "bonafide") & (T.cond == "tel")], sp[(sp.cond == "tel_amr") & (sp.kind == at)])
    add("all spoofs over AMR-NB phone vs bona fide tel", T[(T.kind == "bonafide") & (T.cond == "tel")], sp[sp.cond == "tel_amr"])
    pd.DataFrame(out).to_csv(f"{C.REPORTS}/s6b_{tag}_summary.csv", index=False)
    br = T[T.kind == "bonafide"].groupby("cond").apply(lambda g: pd.Series(dict(n=len(g), bona_reject_pct=100 * float(np.mean(g.score < g.thr)))), include_groups=False).reset_index()
    br.to_csv(f"{C.REPORTS}/s6b_{tag}_bonafide_rejection.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(out).round(2).to_string(index=False)); print(br.round(2).to_string(index=False))


if __name__ == "__main__":
    main()


def build_codec_copy(c):
    """Build only one codec copy of the training clips (low memory; can run while a training job holds the GPU)."""
    import gc
    path = f"{C.WORK}/cmfa_{c}.pkl"
    if os.path.exists(path): return
    items, orig = pickle.load(open(f"{C.WORK}/cmfa_clips.pkl", "rb"))
    y = A.codec_batch([A.bandlimit(f32(w)) for w in orig], c); out = [i16(w) for w in y]; del y; gc.collect()
    pickle.dump(out, open(path + ".part", "wb"), protocol=4); os.replace(path + ".part", path); print("built", path, len(out), flush=True)
