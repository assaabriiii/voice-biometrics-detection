"""S8: end-to-end latency of the final service (speaker engine + Persian LCNN + encrypted store) on CPU, criterion 9.
Enrols the 24 speakers of fold 0 from their enrolment clips, then times 200 verification requests from reading the audio file
to the decision (test clips <= 5 s: genuine clean/noisy-source files, impostor claims, and spoofs).
Also reports the decisions on those requests as a functional check. Thresholds: rotation 0 (fold 0 is that rotation's test fold).
    python -m vbd.latency [n_requests]"""
import os, sys, time, shutil, numpy as np, pandas as pd, torch
from . import config as C
from .system import VoiceAuth
from .train_cm_fa import spoof_dir


def main(n=200, threads=None):
    torch.set_num_threads(int(threads or os.cpu_count())); rng = np.random.default_rng(C.SEED + 90)
    store = f"{C.WORK}/latency_store/templates.sqlite"; shutil.rmtree(os.path.dirname(store), ignore_errors=True)
    t0 = time.time(); cm_name = os.environ.get("VBD_CM", "lcnn"); auth = VoiceAuth(store, device="cpu", rot=0, cm_model=cm_name); load_s = time.time() - t0
    utt = pd.read_csv(f"{C.PROTOCOLS}/fa_eval120_utts.csv"); f0 = utt[utt.fold == 0]
    from . import augment as A
    for s, g in f0[f0.role == "enrol"].groupby("spk"):
        auth.enroll(s, [A.load(f"{C.CV_AUDIO}/{r}") for r in g.rel])
    spks = sorted(f0.spk.unique())
    te = f0[(f0.role == "test") & (f0.sec <= 5.0)].reset_index(drop=True)
    sp = pd.concat([pd.read_csv(f"{C.PROTOCOLS}/fa_spoof_{s}.csv").assign(set=s) for s in ["replay", "vc_knn", "tts_mms_knn"]])
    sp = sp[(sp.fold == 0) & (sp.sec <= 5.0)].reset_index(drop=True)
    reqs = []
    for i in range(n):
        kind = ["genuine", "impostor", "spoof"][i % 3]
        if kind == "spoof":
            r = sp.iloc[int(rng.integers(len(sp)))]; reqs.append((kind, r.spk, f"{spoof_dir(r.set)}/{r.file}"))
        else:
            r = te.iloc[int(rng.integers(len(te)))]
            claim = r.spk if kind == "genuine" else [s for s in spks if s != r.spk][int(rng.integers(len(spks) - 1))]
            reqs.append((kind, claim, f"{C.CV_AUDIO}/{r.rel}"))
    auth.verify_file(*reqs[0][1:])                       # warm-up, not timed
    out = []
    for kind, claim, path in reqs:
        r = auth.verify_file(claim, path); out.append(dict(kind=kind, claim=claim, path=os.path.basename(path), decision=r["decision"], reason=r["reason"], ms=r["ms"]))
    df = pd.DataFrame(out); ms = df.ms.values
    summ = dict(n=len(df), cpu_threads=torch.get_num_threads(), model_load_s=round(load_s, 1), p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)),
                mean_ms=float(ms.mean()), max_ms=float(ms.max()), share_under_2s=float(np.mean(ms < 2000)))
    acc = df.groupby("kind").decision.apply(lambda d: float(np.mean(d == "accept"))).to_dict()
    summ.update({f"accept_rate_{k}": v for k, v in acc.items()})
    pd.DataFrame([summ]).to_csv(f"{C.REPORTS}/s8_latency_final_cpu{os.cpu_count()}core_{torch.get_num_threads()}thread" + ("" if cm_name == "lcnn" else f"_{cm_name}_fft") + ".csv", index=False)
    df.to_csv(f"{C.SCORES}/s8_latency_final_requests_{torch.get_num_threads()}thread" + ("" if cm_name == "lcnn" else f"_{cm_name}_fft") + ".csv", index=False)
    print(pd.DataFrame([summ]).round(3).to_string(index=False)); print(df.groupby(["kind", "reason"]).size().to_string()); print("LATENCY_DONE")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200, sys.argv[2] if len(sys.argv) > 2 else None)
