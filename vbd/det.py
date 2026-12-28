"""DET curves (normal-deviate axes) from the saved score files.
    python -m vbd.det
Writes results/figures/det_sv_main15.png, det_sv_conditions.png, det_cm_attacks.png and the plotted points as CSV."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from . import config as C

TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40]


def det(tar, non, n=600):
    s = np.unique(np.quantile(np.concatenate([tar, non]), np.linspace(0, 1, n)))
    far = np.array([np.mean(non >= t) for t in s]); frr = np.array([np.mean(tar < t) for t in s])
    return far, frr


def axes(ax, title):
    lim = norm.ppf([0.0005, 0.6]); ax.set_xlim(lim); ax.set_ylim(lim)
    tk = norm.ppf(np.array(TICKS) / 100); ax.set_xticks(tk); ax.set_yticks(tk); ax.set_xticklabels(TICKS); ax.set_yticklabels(TICKS)
    ax.set_xlabel("False acceptance rate (%)"); ax.set_ylabel("False rejection rate (%)"); ax.set_title(title); ax.grid(alpha=.3)


def plot(curves, title, path, mark_far=None):
    fig, ax = plt.subplots(figsize=(6, 6)); rows = []
    for name, (tar, non) in curves.items():
        far, frr = det(np.asarray(tar), np.asarray(non)); eps = 1e-4
        ax.plot(norm.ppf(np.clip(far, eps, 1 - eps)), norm.ppf(np.clip(frr, eps, 1 - eps)), label=name, lw=1.6)
        rows += [dict(curve=name, far=a, frr=b) for a, b in zip(far, frr)]
    if mark_far: ax.axvline(norm.ppf(mark_far), color="k", ls=":", lw=1); ax.text(norm.ppf(mark_far), norm.ppf(0.45), f" FAR {100 * mark_far:g}%", fontsize=8)
    axes(ax, title); ax.legend(fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    pd.DataFrame(rows).to_csv(path.replace(".png", "_points.csv"), index=False); print("wrote", path)


def main():
    os.makedirs(C.FIGURES, exist_ok=True)
    main_c = ["clean", "noisy", "tel"]
    sv = {}
    for tag, label in [("s3_zeroshot_ecapa", "ECAPA zero-shot"), ("s4_stage2v2_ecapa", "ECAPA fine-tuned (stage2v2)")]:
        p = f"{C.SCORES}/{tag}_trials.csv.gz"
        if os.path.exists(p): sv[label] = pd.read_csv(p)
    curves = {}
    for label, t in sv.items():
        m = t[t.cond == "main15"]
        if not len(m): m = t[t.cond.isin(main_c)]
        curves[label] = (m.score[m.target == 1].values, m.score[m.target == 0].values)
    plot(curves, "Speaker verification, FA-EVAL-120 main15", f"{C.FIGURES}/det_sv_main15.png", mark_far=0.008)
    t = sv.get("ECAPA fine-tuned (stage2v2)")
    if t is not None:
        curves = {c: (t.score[(t.cond == c) & (t.target == 1)].values, t.score[(t.cond == c) & (t.target == 0)].values)
                  for c in ["clean", "ti5s", "snr10", "g711a", "opus_nb", "amr_nb", "gsm_fr", "tel", "noisy"] if (t.cond == c).any()}
        plot(curves, "Speaker verification (stage2v2) by condition", f"{C.FIGURES}/det_sv_conditions.png", mark_far=0.008)
    s = pd.read_csv(f"{C.SCORES}/s6b_lcnn_e15_g711_scores.csv.gz"); s = s[s.split == "test"]
    b = s[(s.kind == "bonafide") & s.cond.isin(main_c)].score.values; bt = s[(s.kind == "bonafide") & (s.cond == "tel")].score.values
    curves = {}
    for a in ["replay", "vc", "tts"]:
        curves[f"{a}"] = (b, s[(s.kind == a) & (s.cond == "orig")].score.values)
        curves[f"{a} over AMR-NB phone (vs bona fide tel)"] = (bt, s[(s.kind == a) & (s.cond == "tel_amr")].score.values)
    curves["all spoofs (criterion 6)"] = (b, s[(s.kind != "bonafide") & (s.cond == "orig")].score.values)
    # for the CM, 'false acceptance' = spoof accepted, 'false rejection' = bona fide rejected
    plot(curves, "Liveness detector (LCNN, Persian fine-tuned)", f"{C.FIGURES}/det_cm_attacks.png")


if __name__ == "__main__":
    main()
