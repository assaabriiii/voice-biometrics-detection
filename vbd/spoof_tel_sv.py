"""Speaker-engine scores (stage2v2 cosine vs the victim's enrolment template) for the AMR-NB phone versions of the 3,600 spoofs,
so that S7 can report integrated spoof acceptance for attacks played over the phone. Uses the cached copies of vbd.train_cm_fa.
    python -m vbd.spoof_tel_sv      -> results/scores/s5_spoofs_tel_amr_sv.csv.gz"""
import pickle, numpy as np, pandas as pd, torch
from . import config as C, sv as SV, augment as A


def main():
    items, _ = pickle.load(open(f"{C.WORK}/cmfa_clips.pkl", "rb")); amr = pickle.load(open(f"{C.WORK}/cmfa_amr_nb.pkl", "rb"))
    sp = items.index[items.label == 0].values
    enc = SV.load_encoder("ecapa", device="cuda"); enc.mods.embedding_model.load_state_dict(torch.load(f"{C.CKPT}/sv/stage2v2/best.pt", map_location="cuda")); enc.eval()
    utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv"); en = utt[utt.role == "enrol"]
    E = SV.embed(enc, [A.load(f"{C.CV_AUDIO}/{r}") for r in en.rel])
    tpl = {s: (lambda v: v / np.linalg.norm(v))(E[(en.spk == s).values].mean(0)) for s in en.spk.unique()}
    X = SV.embed(enc, [amr[i].astype(np.float32) / 32767.0 for i in sp])
    it = items.loc[sp].reset_index(drop=True)
    it["sv"] = [float(x @ tpl[s]) for x, s in zip(X, it.spk)]
    it[["key", "spk", "fold", "attack", "sv"]].to_csv(f"{C.SCORES}/s5_spoofs_tel_amr_sv.csv.gz", index=False)
    print(it.groupby("attack").sv.median().round(3).to_dict(), "DONE")


if __name__ == "__main__":
    main()
