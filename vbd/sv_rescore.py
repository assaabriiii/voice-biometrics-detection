"""Re-score everything the integrated evaluation needs with another speaker model.
    python -m vbd.sv_rescore stage2v3tel
Writes: results/scores/s4_<name>_ecapa_trials.csv.gz (+ summary / operating points in results/reports, via conditions.evaluate),
        results/scores/s5_<name>_spoof_sv.csv.gz (3,600 spoofs vs their victim's template),
        results/scores/s5_<name>_spoofs_tel_amr_sv.csv.gz (the same spoofs after 300-3400 Hz + AMR-NB)."""
import sys, numpy as np, pandas as pd, torch, soundfile as sf
from . import config as C, sv as SV, augment as A, conditions as CD
from .train_cm_fa import spoof_dir

SETS = {"replay": "replay", "vc_knn": "vc", "tts_mms_knn": "tts"}


def main(name):
    log = lambda *a: print(*a, flush=True)
    enc = SV.load_encoder("ecapa", device="cuda"); enc.mods.embedding_model.load_state_dict(torch.load(f"{C.CKPT}/sv/{name}/best.pt", map_location="cuda")); enc.eval()
    utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv")
    items, wavs = CD.build(utt); log("conditions ready", len(items))
    tr, summ, ops, emb = CD.evaluate(enc, utt, items, wavs, tag=f"s4_{name}_ecapa")
    print(summ.round(2).to_string(index=False)); print(ops.round(2).to_string(index=False))
    en = utt[utt.role == "enrol"]; keys = ["enrol|" + p for p in en.path]
    tpl = {}
    for s, g in en.assign(key=keys).groupby("spk"):
        v = np.mean([emb[k] for k in g.key], 0); tpl[s] = v / np.linalg.norm(v)
    rows, waves = [], []
    for s, att in SETS.items():
        ix = pd.read_csv(f"{C.PROTOCOLS}/fa_spoof_{s}.csv"); d = spoof_dir(s)
        for r in ix.itertuples():
            waves.append(sf.read(f"{d}/{r.file}", dtype="float32")[0]); rows.append((f"{s}|{r.file}", r.spk, int(r.fold), att))
    sp = pd.DataFrame(rows, columns=["key", "spk", "fold", "attack"]); log("spoofs", len(sp))
    E = SV.embed(enc, waves); sp["sv"] = [float(e @ tpl[s]) for e, s in zip(E, sp.spk)]
    sp.to_csv(f"{C.SCORES}/s5_{name}_spoof_sv.csv.gz", index=False)
    tel = A.codec_batch([A.bandlimit(w) for w in waves], "amr_nb"); E = SV.embed(enc, tel)
    sp.assign(sv=[float(e @ tpl[s]) for e, s in zip(E, sp.spk)]).to_csv(f"{C.SCORES}/s5_{name}_spoofs_tel_amr_sv.csv.gz", index=False)
    log("median sv as generated / over phone:", sp.groupby("attack").sv.median().round(3).to_dict()); log("SV_RESCORE_DONE")


if __name__ == "__main__":
    main(sys.argv[1])
