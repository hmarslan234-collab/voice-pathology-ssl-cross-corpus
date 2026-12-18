# Result figures 2-5 and supplementary Figure S1 for the voice-pathology cross-corpus study.
# Reads CSV files from the results bundle folder (argument or default) and writes PNG (600 dpi) and PDF files.
import re, sys, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bundle/results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/claude/work/out")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})
COL = dict(age="#7A7A7A", praat="#6B4C9A", pm="#9C86C9", ssl="#009E73", w2v="#009E73", hub="#E69F00", wlm="#0072B2",
           naive="#D55E00", matched="#0072B2", alarm="#D55E00")
NAMES = {"SVD": "SVD", "VOICED": "VOICED", "PVQD44k": "PVQD-44k", "PVQDPT": "PVQD-PT"}

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

nv = pd.read_csv(RES / "naive_vs_controlled.csv")
bw = pd.read_csv(RES / "baseline_within_wb16k.csv")
pw = pd.read_csv(RES / "probe_within_wb16k.csv")
ci = pd.read_csv(RES / "corpus_identity_v2.csv")
ls = {v: pd.read_csv(RES / f"loco_summary_{v}.csv") for v in ("wb16k", "bl8k")}
sv = pd.read_csv(RES / "severity_sensitivity_pvqd.csv")
lr = pd.read_csv(RES / "loco_results.csv")

# ---------------- Figure 2: inflation ----------------
# Shows: Evaluation inflation: panel a is a paired dot plot of SVD within-corpus AUC on all adults versus the age-sex-matched set for six feature sets; panel b is pooled random-split AUC versus leave-one-corpus-out (LOCO) macro AUC for four feature sets.
# Methods: 1. Within-corpus AUCs come from speaker-disjoint 5-fold CV (2 repeats) with a standardised logistic regression. 2. Matched = age x sex coarsened matching (297 vs 297); naive = all 1,529 adult SVD recordings. 3. Pooled random split mixes the four domains (n = 1,921); LOCO trains on the other corpora and tests the held-out one (wideband, macro over 3 corpora).
sub = nv[nv.set == "SVD"].set_index("feature")
matched = {"age_sex": pw[(pw.set == "SVD_matched") & (pw.model == "age_sex")].auc_mean.iloc[0],
           "praat": bw[(bw.set == "SVD_matched") & (bw.features == "praat") & (bw.clf == "logreg")].auc_mean.iloc[0],
           "praat+mfcc": bw[(bw.set == "SVD_matched") & (bw.features == "praat+mfcc") & (bw.clf == "logreg")].auc_mean.iloc[0]}
for f, (m, l) in {"wav2vec2_L1": ("wav2vec2", 1), "hubert_L6": ("hubert", 6), "wavlm_L0": ("wavlm", 0), "wavlm_L6": ("wavlm", 6)}.items():
    matched[f] = pw[(pw.set == "SVD_matched") & (pw.model == m) & (pw.layer == l)].auc_mean.iloc[0]
order = ["age_sex", "praat", "praat+mfcc", "wav2vec2_L1", "hubert_L6", "wavlm_L0"]
lab = {"age_sex": "Age + sex", "praat": "Praat", "praat+mfcc": "Praat + MFCC", "wav2vec2_L1": "wav2vec 2.0 L1", "hubert_L6": "HuBERT L6", "wavlm_L0": "WavLM L0"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
y = np.arange(len(order))[::-1]
for yi, f in zip(y, order):
    a.plot([matched[f], sub.loc[f, "auc"]], [yi, yi], color="#B0B0B0", lw=1.2, zorder=1)
a.scatter([matched[f] for f in order], y, s=34, color=COL["matched"], zorder=3, label="Age/sex-matched (n = 594)")
a.scatter([sub.loc[f, "auc"] for f in order], y, s=34, color=COL["naive"], marker="D", zorder=3, label="All adults (n = 1,529)")
a.axvline(0.5, color="#555", lw=0.6, ls=(0, (3, 2)))
a.set_yticks(y); a.set_yticklabels([lab[f] for f in order]); a.set_xlim(0.45, 0.92); a.set_xlabel("Within-corpus AUC (SVD)")
a.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8)
a.text(sub.loc["age_sex", "auc"] + 0.012, y[0], f"{sub.loc['age_sex','auc']:.2f}", va="center", fontsize=7, color=COL["naive"])
a.text(matched["age_sex"] - 0.012, y[0], f"{matched['age_sex']:.2f}", va="center", ha="right", fontsize=7, color=COL["matched"])
letter(a, "a", -0.42)
pool = nv[nv.set == "POOLED_random_split"].set_index("feature")["auc"]
loco = ls["wb16k"][ls["wb16k"].target == "macro"].set_index("row")
rows = [("Age + sex", pool["age_sex"], loco.loc["age_sex", "auc_mean"]), ("Praat", pool["praat"], loco.loc["praat", "auc_mean"]),
        ("Praat + MFCC", pool["praat+mfcc"], loco.loc["praat+mfcc", "auc_mean"]), ("wav2vec 2.0 L1\n(SSL, pooled)\nSSL selected (LOCO)", pool["wav2vec2_L1"], loco.loc["SSL any (selected)", "auc_mean"])]
xs = np.arange(4); w = 0.36
b.bar(xs - w / 2, [r[1] for r in rows], w, color=COL["naive"], label="Pooled random split", edgecolor="black", lw=0.4)
b.bar(xs + w / 2, [r[2] for r in rows], w, color=COL["matched"], label="Leave-one-corpus-out", edgecolor="black", lw=0.4)
for xi, r in zip(xs, rows):
    b.text(xi - w / 2, r[1] + 0.012, f"{r[1]:.2f}", ha="center", fontsize=7); b.text(xi + w / 2, r[2] + 0.012, f"{r[2]:.2f}", ha="center", fontsize=7)
b.axhline(0.5, color="#555", lw=0.6, ls=(0, (3, 2)))
b.set_xticks(xs); b.set_xticklabels(["Age\n+ sex", "Praat", "Praat\n+ MFCC", "SSL"]); b.set_ylim(0.4, 0.92); b.set_ylabel("AUC (wideband)")
b.legend(loc="upper right", bbox_to_anchor=(1.02, 1.12), ncol=1, handletextpad=0.4)
letter(b, "b", -0.22)
save(fig, "Figure2_inflation")

# ---------------- Figure 3: LOCO ----------------
# Shows: Leave-one-corpus-out AUC: panel a lists macro AUC with 95% bootstrap CI for nine feature sets in the wideband (filled) and 8 kHz-limited (open) variants; panel b gives per-corpus AUC for four feature sets (wideband).
# Methods: 1. Train on three corpora, test on the fourth (PVQD held out as one corpus, sites scored separately). 2. SSL layer chosen only from transfer among the training corpora. 3. Macro = mean of SVD, VOICED and the two-site PVQD mean. 4. CIs from 2,000 speaker-level stratified bootstrap resamples.
mrows = [("age_sex", "Age + sex"), ("praat", "Praat"), ("mfcc", "MFCC"), ("praat+mfcc", "Praat + MFCC"), ("wav2vec2 (layer selected)", "wav2vec 2.0, selected layer"),
         ("hubert (layer selected)", "HuBERT, selected layer"), ("wavlm (layer selected)", "WavLM, selected layer"), ("SSL any (selected)", "Best SSL, selected layer"), ("wav2vec2 L6 (fixed)", "wav2vec 2.0, fixed L6")]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.62))
y = np.arange(len(mrows))[::-1]
for var, mk, fc, off in [("wb16k", "o", None, 0.13), ("bl8k", "D", "white", -0.13)]:
    d = ls[var][ls[var].target == "macro"].set_index("row")
    for yi, (k, _) in zip(y, mrows):
        r = d.loc[k]; c = COL["age"] if k == "age_sex" else (COL["ssl"] if ("SSL" in k or "wav2vec2" in k or "hubert" in k or "wavlm" in k) else COL["praat"])
        a.plot([r.lo, r.hi], [yi + off] * 2, color=c, lw=1.1, zorder=2)
        a.scatter([r.auc_mean], [yi + off], s=22, marker=mk, facecolor=(c if fc is None else "white"), edgecolor=c, lw=0.9, zorder=3)
a.axvline(0.5, color="#555", lw=0.6, ls=(0, (3, 2)))
a.set_yticks(y); a.set_yticklabels([m[1] for m in mrows]); a.set_xlim(0.45, 0.78); a.set_xlabel("Macro AUC, held-out corpus")
a.scatter([], [], s=22, marker="o", color="#444", label="Wideband (16 kHz)"); a.scatter([], [], s=22, marker="D", facecolor="white", edgecolor="#444", label="8 kHz-limited")
a.legend(loc="upper right", handletextpad=0.1)
letter(a, "a", -0.62)
tg = ["SVD", "VOICED", "PVQD44k", "PVQDPT"]; feats = [("age_sex", "Age + sex", COL["age"]), ("praat", "Praat", COL["praat"]), ("praat+mfcc", "Praat + MFCC", COL["pm"]), ("SSL any (selected)", "Best SSL, selected layer", COL["ssl"])]
d = ls["wb16k"]
yy = np.arange(len(tg))[::-1]
for j, (k, nm, c) in enumerate(feats):
    off = (j - 1.5) * 0.17
    for yi, t in zip(yy, tg):
        r = d[(d.row == k) & (d.target == t)].iloc[0]
        b.plot([r.lo, r.hi], [yi + off] * 2, color=c, lw=1.0, zorder=2); b.scatter([r.auc_mean], [yi + off], s=20, color=c, zorder=3, label=nm if yi == yy[0] else None)
b.axvline(0.5, color="#555", lw=0.6, ls=(0, (3, 2)))
b.set_yticks(yy); b.set_yticklabels([NAMES[t] for t in tg]); b.set_xlim(0.3, 0.95); b.set_xlabel("AUC on held-out corpus")
b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handletextpad=0.1, columnspacing=1.0)
letter(b, "b", -0.30)
save(fig, "Figure3_LOCO")

# ---------------- Figure 4: layers ----------------
# Shows: Layer profiles of the three frozen encoders: panel a gives mean within-corpus pathology AUC across the four domains; panel b gives corpus-identity balanced accuracy in healthy speakers (chance 0.25), wideband, by transformer layer.
# Methods: 1. Panel a averages speaker-disjoint 5-fold AUC (2 repeats) over the four matched or adult-balanced sets for each layer. 2. Panel b predicts which of the four domains a healthy recording comes from (5-fold, n = 297, 48, 41, 22) using logistic regression on layers 0, 2, 4, 6, 8, 10 and 12.
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.32))
mc = {"wav2vec2": ("wav2vec 2.0", COL["w2v"], "o"), "hubert": ("HuBERT", COL["hub"], "s"), "wavlm": ("WavLM", COL["wlm"], "^")}
for m, (nm, c, mk) in mc.items():
    g = pw[(pw.model == m)].groupby("layer").auc_mean.mean()
    a.plot(g.index, g.values, color=c, marker=mk, ms=3.5, lw=1.2, label=nm)
    sel = ci[(ci.variant == "wb16k") & ci.feature.str.startswith(m + "_L")].copy(); sel["layer"] = sel.feature.str.extract(r"_L(\d+)").astype(int)
    sel = sel.sort_values("layer"); b.plot(sel.layer, sel.bal_acc, color=c, marker=mk, ms=3.5, lw=1.2, label=nm)
a.axhline(0.5, color="#555", lw=0.6, ls=(0, (3, 2))); b.axhline(0.25, color="#555", lw=0.6, ls=(0, (3, 2)))
b.text(12.2, 0.255, "chance", fontsize=7, color="#555", va="bottom", ha="right")
a.set_xlabel("Transformer layer (0 = embedding output)"); a.set_ylabel("Mean within-corpus AUC"); b.set_xlabel("Transformer layer (0 = embedding output)"); b.set_ylabel("Corpus-identity balanced accuracy")
a.set_xticks(range(0, 13, 2)); b.set_xticks(range(0, 13, 2)); a.legend(loc="upper right", handletextpad=0.2)
b.set_ylim(0.2, 0.82); a.margins(y=0.08)
letter(a, "a", -0.2); letter(b, "b", -0.2)
save(fig, "Figure4_layers")

# ---------------- Figure 5: severity ----------------
# Shows: Severity-stratified AUC on held-out PVQD sites (trained on SVD + VOICED, wideband): AUC with 95% CI for three label definitions and three feature sets, separately for PVQD-44k and PVQD-PT.
# Methods: 1. Train on SVD and VOICED, test on one PVQD site. 2. Broad label: normal vs mild + moderate + severe; mild-only: normal vs mild; strict: normal vs moderate + severe (mild excluded). 3. CIs by speaker-level bootstrap (2,000 resamples).
def parse(s):
    m = re.match(r"([\d.]+) \[([\d.]+),([\d.]+)\] n=(\d+)/(\d+)", s); return float(m[1]), float(m[2]), float(m[3]), int(m[4]), int(m[5])
cols = [("all_broad", "All dysphonic"), ("normal_vs_mild", "Normal vs mild"), ("normal_vs_mod_sev_STRICT", "Normal vs moderate/severe")]
fl = [("praat", "Praat", COL["praat"]), ("praat+mfcc", "Praat + MFCC", COL["pm"]), ("SSL selected (wav2vec2_L1)", "SSL (wav2vec 2.0 L1)", COL["ssl"])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax_, site in zip(axs, ["PVQD44k", "PVQDPT"]):
    g = sv[(sv.variant == "wb16k") & (sv.site == site)].set_index("feature")
    ypos = np.arange(len(cols))[::-1]
    for j, (k, nm, c) in enumerate(fl):
        off = (j - 1) * 0.2
        for yi, (cc, _) in zip(ypos, cols):
            v, lo, hi, npos, nneg = parse(g.loc[k, cc])
            ax_.plot([lo, hi], [yi + off] * 2, color=c, lw=1.1, zorder=2); ax_.scatter([v], [yi + off], s=20, color=c, zorder=3, label=nm if yi == ypos[0] else None)
    ax_.axvline(0.5, color="#555", lw=0.6, ls=(0, (3, 2))); ax_.set_xlim(0.25, 1.02); ax_.set_xlabel("AUC")
    ax_.set_title(NAMES[site], loc="left", fontsize=8)
    for yi, (cc, _) in zip(ypos, cols):
        npos, nneg = parse(g.iloc[0][cc])[3:]; ax_.text(0.27, yi, f"n = {npos} vs {nneg}", fontsize=7, ha="left", va="center", color="#444")
axs[0].set_yticks(np.arange(len(cols))[::-1]); axs[0].set_yticklabels([c[1] for c in cols])
axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=3, handletextpad=0.1, columnspacing=1.0)
letter(axs[0], "a", -0.55, 1.06); letter(axs[1], "b", -0.06, 1.06)
save(fig, "Figure5_severity")

# ---------------- Figure S1: pairwise transfer heatmaps ----------------
# Shows: Pairwise transfer AUC for Praat + MFCC (train corpus in rows, test corpus in columns) in the wideband and 8 kHz-limited variants.
# Methods: 1. Train on one domain (logistic regression on Praat + MFCC), test on each other domain. 2. SVD and PVQD-44k use matched sets; PVQD-PT uses all adults.
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.35))
dom = ["SVD", "VOICED", "PVQD44k", "PVQDPT"]
for ax_, var in zip(axs, ["wb16k", "bl8k"]):
    d = lr[(lr.variant == var) & (lr.feature == "praat+mfcc") & lr.train.isin(dom) & lr.target.isin(dom)]
    M = np.full((4, 4), np.nan)
    for _, r in d.iterrows(): M[dom.index(r.train), dom.index(r.target)] = r.auc
    im = ax_.imshow(M, cmap="viridis", vmin=0.5, vmax=0.9)
    for i in range(4):
        for j in range(4):
            if not np.isnan(M[i, j]): ax_.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] < 0.72 else "black")
    ax_.set_xticks(range(4)); ax_.set_xticklabels([NAMES[x] for x in dom], rotation=30, ha="right"); ax_.set_yticks(range(4)); ax_.set_yticklabels([NAMES[x] for x in dom])
    ax_.set_xlabel("Test corpus"); ax_.set_ylabel("Training corpus"); ax_.set_title("Wideband (16 kHz)" if var == "wb16k" else "8 kHz-limited", loc="left", fontsize=8)
    for s in ax_.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("AUC (0.5 = chance)"); cb.outline.set_visible(False)
save(fig, "FigureS1_pairwise")
print("done", sorted(p.name for p in OUT.glob("*.png")))
