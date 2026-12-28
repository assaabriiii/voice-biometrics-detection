"""S7: integrated decision = speaker engine AND liveness detector (accept only if both scores pass their thresholds).
Inputs: speaker trials of stage2v2 (results/scores/s4_stage2v2_ecapa_trials.csv.gz), spoof-vs-victim speaker cosines
(results/scores/s5_<set>_zeroshot_scores.csv.gz) and the per-rotation countermeasure scores (results/scores/s6b_<tag>_scores.csv.gz).
Per rotation k (test fold k, validation fold k+1), both thresholds come from the validation fold only:
  speaker threshold: FAR 0.8% on validation impostor trials (as for criteria 1-2);
  liveness threshold, rule 'sa8': the lowest threshold whose integrated spoof acceptance on the validation fold is <= 8%;
                      rule 'cm_eer': the countermeasure's validation EER threshold (for comparison).
Test-fold decisions are pooled over the 5 rotations. 95% CIs: bootstrap over test speakers (claimed identity).
    python -m vbd.fusion lcnn_e15"""
import sys, numpy as np, pandas as pd
from . import config as C, metrics as M
from .data import rotation

MAIN = ["clean", "noisy", "tel"]; SETS = {"replay": "replay", "vc_knn": "vc", "tts_mms_knn": "tts"}


def boot(df, col, groups="spk", n=1000, seed=0):
    rng = np.random.default_rng(seed); g = {k: v[col].values for k, v in df.groupby(groups)}; keys = list(g)
    vals = [np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))]).mean() for _ in range(n)]
    return 100 * np.quantile(vals, 0.025), 100 * np.quantile(vals, 0.975)


def main(tag="lcnn_e15", sa_target=0.08, sv_name="stage2v2"):
    tr = pd.read_csv(f"{C.SCORES}/s4_{sv_name}_ecapa_trials.csv.gz"); tr = tr[tr.cond.isin(MAIN)]
    tr = tr.rename(columns={"score": "sv"}); tr["cond"] = tr.key.str.split("|").str[0]
    cm = pd.read_csv(f"{C.SCORES}/s6b_{tag}_scores.csv.gz")
    if sv_name == "stage2v2":
        sp = []
        for s, att in SETS.items():
            z = pd.read_csv(f"{C.SCORES}/s5_{s}_zeroshot_scores.csv.gz"); z["key"] = s + "|" + z.file; z["attack"] = att; sp.append(z[["key", "spk", "fold", "attack", "sv_cos"]])
        sp = pd.concat(sp, ignore_index=True).rename(columns={"sv_cos": "sv"})
    else:
        sp = pd.read_csv(f"{C.SCORES}/s5_{sv_name}_spoof_sv.csv.gz")
    import os
    telp = f"{C.SCORES}/s5_spoofs_tel_amr_sv.csv.gz" if sv_name == "stage2v2" else f"{C.SCORES}/s5_{sv_name}_spoofs_tel_amr_sv.csv.gz"; tel = pd.read_csv(telp) if os.path.exists(telp) else None
    rows, thr_rows = {"gen": [], "imp": [], "spoof": [], "tel": []}, []
    for k in range(5):
        r = rotation(k); c = cm[cm.rot == k]
        def part(fold, split):
            cc = c[(c.split == split) & (c.fold == fold)]
            b = cc[cc.kind == "bonafide"].set_index("key").score; s = cc[(cc.kind != "bonafide") & (cc.cond == "orig")].set_index("key").score
            t = tr[tr.fold == fold].copy(); t["cm"] = t.key.map(b)
            q = sp[sp.fold == fold].copy(); q["cm"] = q.key.map(s)
            assert t.cm.notna().all() and q.cm.notna().all(), (k, split)
            return t, q
        vt, vq = part(r["val"], "val"); tt, tq = part(r["test"], "test")
        if tel is not None:   # spoofs played over the AMR-NB phone chain, test fold (thresholds unchanged)
            ct = c[(c.split == "test") & (c.fold == r["test"]) & (c.kind != "bonafide") & (c.cond == "tel_amr")].set_index("key").score
            tq_tel = tel[tel.fold == r["test"]].copy(); tq_tel["cm"] = tq_tel.key.map(ct); assert tq_tel.cm.notna().all()
        th_sv = M.thr_at_far(vt.sv[vt.target == 0].values, 0.008)
        vg = vt[vt.target == 1]; ok_sv = vq.sv.values >= th_sv
        cands = np.unique(np.concatenate([vq.cm.values, vg.cm.values]))
        sa = np.array([np.mean(ok_sv & (vq.cm.values >= t)) for t in cands])
        th_sa = float(cands[np.argmax(sa <= sa_target)]) if (sa <= sa_target).any() else float(cands[-1])
        th_eer = float(c[c.split == "val"].thr.iloc[0])
        th_sap = th_sa
        if tel is not None:   # 'sa8p': the constraint must also hold for the phone versions of the validation spoofs
            cv = c[(c.split == "val") & (c.fold == r["val"]) & (c.kind != "bonafide") & (c.cond == "tel_amr")].set_index("key").score
            vq_tel = tel[tel.fold == r["val"]].copy(); vq_tel["cm"] = vq_tel.key.map(cv); assert vq_tel.cm.notna().all()
            ok_tel = vq_tel.sv.values >= th_sv
            cands2 = np.unique(np.concatenate([cands, vq_tel.cm.values]))
            sa_o = np.array([np.mean(ok_sv & (vq.cm.values >= t)) for t in cands2]); sa_t = np.array([np.mean(ok_tel & (vq_tel.cm.values >= t)) for t in cands2])
            good = (sa_o <= sa_target) & (sa_t <= sa_target); th_sap = float(cands2[np.argmax(good)]) if good.any() else float(cands2[-1])
        thr_rows.append(dict(rot=k, test_fold=r["test"], val_fold=r["val"], th_sv=th_sv, th_cm_sa8=th_sa, th_cm_eer=th_eer, th_cm_sa8p=th_sap))
        # linear fusion: f = sv + w * clip(cm, -5, 5); weight and threshold chosen on the validation fold to minimise FRR
        # subject to FAR <= 0.8% and spoof acceptance <= 8% (validation)
        fz = lambda d, w: d.sv.values + w * np.clip(d.cm.values, -5, 5)
        vi = vt[vt.target == 0]; best = None
        for w in [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]:
            t_far = M.thr_at_far(fz(vi, w), 0.008); fs = np.sort(fz(vq, w))[::-1]
            t_sa = float(np.nextafter(fs[int(np.floor(sa_target * len(fs)))], np.inf))
            t = max(t_far, t_sa); frr_v = float(np.mean(fz(vg, w) < t))
            if best is None or frr_v < best[2]: best = (w, t, frr_v)
        w_lin, th_lin, _ = best; thr_rows[-1].update(w_lin=w_lin, th_lin=th_lin)
        for name, th_cm in [("sa8", th_sa), ("sa8p", th_sap), ("cm_eer", th_eer), ("sv_only", -np.inf), ("linear", None)]:
            acc = (lambda d: fz(d, w_lin) >= th_lin) if name == "linear" else (lambda d, th_cm=th_cm: (d.sv.values >= th_sv) & (d.cm.values >= th_cm))
            g = tt[tt.target == 1]; i = tt[tt.target == 0]
            rows["gen"].append(g.assign(rule=name, accept=acc(g), spk=g.test_spk)); rows["imp"].append(i.assign(rule=name, accept=acc(i), spk=i.model_spk))
            rows["spoof"].append(tq.assign(rule=name, accept=acc(tq)))
            if tel is not None: rows["tel"].append(tq_tel.assign(rule=name, accept=acc(tq_tel)))
    G, I, S = (pd.concat(rows[x], ignore_index=True) for x in ["gen", "imp", "spoof"])
    G["rej"] = (~G.accept).astype(float); I["acc"] = I.accept.astype(float); S["acc"] = S.accept.astype(float)
    T = pd.concat(rows["tel"], ignore_index=True) if rows["tel"] else None
    if T is not None: T["acc"] = T.accept.astype(float)
    out = []
    for rule in ["sv_only", "cm_eer", "sa8", "sa8p", "linear"]:
        g, i, s = G[G.rule == rule], I[I.rule == rule], S[S.rule == rule]
        d = dict(rule=rule, n_gen=len(g), n_imp=len(i), n_spoof=len(s),
                 frr=100 * g.rej.mean(), frr_ci=boot(g, "rej"), far=100 * i.acc.mean(), far_ci=boot(i, "acc"),
                 spoof_accept=100 * s.acc.mean(), spoof_accept_ci=boot(s, "acc"))
        for c_ in MAIN: d[f"frr_{c_}"] = 100 * g[g.cond == c_].rej.mean()
        for a_ in ["replay", "vc", "tts"]: d[f"sa_{a_}"] = 100 * s[s.attack == a_].acc.mean()
        if T is not None:
            tt_ = T[T.rule == rule]; d["sa_over_phone"] = 100 * tt_.acc.mean(); d["sa_over_phone_ci"] = boot(tt_, "acc")
            for a_ in ["replay", "vc", "tts"]: d[f"sa_phone_{a_}"] = 100 * tt_[tt_.attack == a_].acc.mean()
        out.append(d)
    suf = "" if sv_name == "stage2v2" else f"__{sv_name}"
    o = pd.DataFrame(out); o.to_csv(f"{C.REPORTS}/s7_fusion_{tag}{suf}.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(f"{C.REPORTS}/s7_fusion_{tag}{suf}_thresholds.csv", index=False)
    pd.set_option("display.width", 250); print(o.round(2).to_string(index=False)); print(pd.DataFrame(thr_rows).round(3).to_string(index=False)); print("FUSION_DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lcnn_e15", 0.08, sys.argv[2] if len(sys.argv) > 2 else "stage2v2")
