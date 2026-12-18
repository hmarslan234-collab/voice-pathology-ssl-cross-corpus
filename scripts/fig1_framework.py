# Figure 1: study framework drawn as 3D objects (isometric projection with per-face lighting).
# Requires: numpy, pandas, matplotlib. Reads results/loco_summary_bl8k.csv for the outcome pillars.
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, Circle
from matplotlib.colors import to_rgb

C = dict(vermilion="#D55E00", blue="#0072B2", green="#009E73", purple="#6B4C9A", teal="#1B9E9E",
         amber="#E69F00", grey="#7A7A7A", sky="#56B4E9", ink="#1a1a1a", panel="#F4F5F7", slate="#8FA3B8")
LIGHT = np.array([0.35, -0.55, 0.76]); LIGHT /= np.linalg.norm(LIGHT)

def shade(c, n):
    k = min(0.50 + 0.575 * max(0.0, float(np.dot(n, LIGHT))), 1.1)
    return tuple(np.clip(np.array(to_rgb(c)) * k, 0, 1))

class Scene:
    def __init__(self, ax, ox, oy, k): self.ax, self.ox, self.oy, self.k = ax, ox, oy, k
    def p(self, x, y, z): return (self.ox + self.k * (x - y) * 0.866, self.oy + self.k * (z + (x + y) * 0.5))
    def poly(self, pts, color, n, zo, lw=0.35, ec=None, alpha=1.0):
        fc = shade(color, n)
        self.ax.add_patch(Polygon([self.p(*q) for q in pts], closed=True, fc=fc, ec=ec or C["ink"], lw=lw, zorder=zo, alpha=alpha, joinstyle="round"))
    def box(self, x, y, z, dx, dy, dz, color, zo=2, lw=0.35, ec=None, alpha=1.0):
        self.poly([(x, y, z), (x, y + dy, z), (x, y + dy, z + dz), (x, y, z + dz)], color, (-1, 0, 0), zo, lw, ec, alpha)
        self.poly([(x, y, z), (x + dx, y, z), (x + dx, y, z + dz), (x, y, z + dz)], color, (0, -1, 0), zo, lw, ec, alpha)
        self.poly([(x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)], color, (0, 0, 1), zo, lw, ec, alpha)
    def cyl(self, cx, cy, z, r, h, color, zo=2, n=40):
        th = np.linspace(3 * np.pi / 4, 7 * np.pi / 4, n)
        for a, b in zip(th[:-1], th[1:]):
            m = (a + b) / 2; nrm = (np.cos(m), np.sin(m), 0); col = shade(color, nrm)
            pts = [(cx + r * np.cos(a), cy + r * np.sin(a), z), (cx + r * np.cos(b), cy + r * np.sin(b), z),
                   (cx + r * np.cos(b), cy + r * np.sin(b), z + h), (cx + r * np.cos(a), cy + r * np.sin(a), z + h)]
            self.ax.add_patch(Polygon([self.p(*q) for q in pts], closed=True, fc=col, ec=col, lw=0.3, zorder=zo))
        top = [(cx + r * np.cos(t), cy + r * np.sin(t), z + h) for t in np.linspace(0, 2 * np.pi, 72)]
        self.ax.add_patch(Polygon([self.p(*q) for q in top], closed=True, fc=shade(color, (0, 0, 1)), ec=C["ink"], lw=0.35, zorder=zo + 0.1))
        for f, col, lw in ((0, C["ink"], 0.35), (1 / 3, (1, 1, 1, 0.6), 0.5), (2 / 3, (1, 1, 1, 0.6), 0.5)):
            arc = [self.p(cx + r * np.cos(t), cy + r * np.sin(t), z + h * f) for t in th]
            self.ax.plot(*zip(*arc), color=col, lw=lw, zorder=zo + 0.05)
    def blocks(self, x0, y0, z0, nx, ny, nz, color, zo=2):
        cells = [(i, j, kk) for i in range(nx) for j in range(ny) for kk in range(nz)]
        for i, j, kk in sorted(cells, key=lambda t: (-(t[0] + t[1]), t[2])):
            self.box(x0 + i, y0 + j, z0 + kk, 1, 1, 1, color, zo + 0.01 * (nz - kk) * 0 + 0.001 * (kk + 1), lw=0.3)


def build(res_dir="results", out="figure1_framework.png"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 600})
    FT, FB = 8, 7
    Wf, Hf = 7.2, 6.0
    fig, ax = plt.subplots(figsize=(Wf, Hf)); ax.set_xlim(0, Wf); ax.set_ylim(0, Hf); ax.set_aspect("equal"); ax.axis("off")
    W, H, G = 2.30, 2.90, 0.12
    X = [0.03, 0.03 + W + G, 0.03 + 2 * (W + G)]; Y = [0.03 + H + G, 0.03]
    org = {1: (X[0], Y[0]), 2: (X[1], Y[0]), 3: (X[2], Y[0]), 4: (X[0], Y[1]), 5: (X[1], Y[1]), 6: (X[2], Y[1])}
    titles = {1: "Three public corpora", 2: "One recording unit", 3: "Age- and sex-matched cohorts",
              4: "Frozen feature sets", 5: "Leave-one-corpus-out", 6: "Outcome: macro AUC"}
    for i, (x, y) in org.items():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.06", fc=C["panel"], ec="#D6DAE0", lw=0.5, zorder=0))
        ax.add_patch(Circle((x + 0.15, y + H - 0.17), 0.095, fc=C["ink"], ec="none", zorder=5))
        ax.text(x + 0.15, y + H - 0.17, str(i), color="white", ha="center", va="center", fontsize=FB, fontweight="bold", zorder=6)
        ax.text(x + 0.30, y + H - 0.17, titles[i], ha="left", va="center", fontsize=FT, fontweight="bold", zorder=6)
    T = lambda x, y, s, **k: ax.text(x, y, s, fontsize=k.pop("fs", FB), **k)
    # ---------- 1 corpora ----------
    x0, y0 = org[1]
    s = Scene(ax, x0 + 0.42, y0 + 1.95, 0.235)
    for (cx, cy, name, sub, adults, cols) in [(0, 0, "SVD", "German, 50 kHz", "1,529 adults", [C["teal"]]),
                                              (1.8, -1.8, "VOICED", "Italian, 8 kHz", "208 adults", [C["amber"]]),
                                              (3.6, -3.6, "PVQD", "English, 2 sites", "184 adults", [C["purple"], "#9C86C9"])]:
        if len(cols) == 1: s.cyl(cx, cy, 0, 0.8, 1.6, cols[0], zo=2 - cx * 0.01)
        else:
            s.cyl(cx, cy, 0, 0.8, 0.8, cols[0], zo=2 - cx * 0.01); s.cyl(cx, cy, 0.82, 0.8, 0.8, cols[1], zo=2.5 - cx * 0.01)
    # text block beneath: three columns
    xs = [x0 + 0.42 + 0.235 * 0.866 * v for v in (0, 1.8 * 2, 3.6 * 2)]
    for xx, (name, sub, adults) in zip(xs, [("SVD", "German\n50 kHz", "1,529\nadults"), ("VOICED", "Italian\n8 kHz", "208\nadults"), ("PVQD", "English\n2 sites", "184\nadults")]):
        T(xx, y0 + 1.46, name, ha="center", va="top", fontweight="bold")
        T(xx, y0 + 1.30, sub, ha="center", va="top", linespacing=1.15)
        T(xx, y0 + 0.86, adults, ha="center", va="top", color="#444", linespacing=1.1)
    T(x0 + W / 2, y0 + 0.12, "Labels: diagnosis (SVD, VOICED);\nperceptual ratings (PVQD)", ha="center", va="bottom", color="#444", linespacing=1.15)
    # ---------- 2 recording unit ----------
    x0, y0 = org[2]
    t = np.linspace(0, 1, 400)
    wide = 0.62 * np.sin(2 * np.pi * 9 * t) + 0.30 * np.sin(2 * np.pi * 27 * t + 0.6) + 0.14 * np.sin(2 * np.pi * 63 * t + 1.1)
    band = 0.62 * np.sin(2 * np.pi * 9 * t) + 0.30 * np.sin(2 * np.pi * 27 * t + 0.6)
    for oy, wf, lab, col in [(y0 + 1.80, wide, "Wideband copy (16 kHz)", C["sky"]), (y0 + 0.90, band, "8 kHz-limited copy", C["slate"])]:
        s = Scene(ax, x0 + 0.45, oy, 0.17)
        s.box(0, 0, 0, 4.4, 0.55, 1.15, col, zo=2)
        xs_ = 0.12 + t * 4.16; zs = 0.575 + wf * 0.34
        pts = [s.p(x, 0, z) for x, z in zip(xs_, zs)]
        ax.plot(*zip(*pts), color=C["ink"], lw=0.5, zorder=3.5)
        T(x0 + 0.20, oy - 0.07, lab, ha="left", va="top")
    T(x0 + W / 2, y0 + 0.12, "0.5 s steady mid-vowel window of a\nsustained /a/, level-normalised", ha="center", va="bottom", color="#444", linespacing=1.15)
    # ---------- 3 matched cohorts ----------
    x0, y0 = org[3]
    s = Scene(ax, x0 + 0.50, y0 + 1.22, 0.19); s.blocks(0, 0, 0, 3, 2, 3, C["vermilion"], zo=2)
    s2 = Scene(ax, x0 + 1.45, y0 + 1.22, 0.19); s2.blocks(0, 0, 0, 3, 2, 3, C["blue"], zo=2)
    T(x0 + 0.78, y0 + 1.10, "297", ha="center", va="top", fontweight="bold", fs=FT, color=C["vermilion"])
    T(x0 + 1.72, y0 + 1.10, "297", ha="center", va="top", fontweight="bold", fs=FT, color=C["blue"])
    T(x0 + 1.25, y0 + 1.10, "=", ha="center", va="top", fs=FT)
    T(x0 + 0.78, y0 + 0.88, "dysphonic", ha="center", va="top"); T(x0 + 1.72, y0 + 0.88, "normal", ha="center", va="top")
    T(x0 + W / 2, y0 + 0.12, "SVD age gap (SMD) 1.64 to 0.14\nVOICED 48:48, PVQD-44k 41:41\nPVQD-PT 39:22 (age balanced)", ha="center", va="bottom", color="#444", linespacing=1.15)
    # ---------- 4 frozen features ----------
    x0, y0 = org[4]
    s = Scene(ax, x0 + 0.70, y0 + 1.10, 0.19)
    ramp = plt.cm.YlGn(np.linspace(0.30, 0.95, 13))
    for i in range(13): s.box(0, 0, i * 0.24, 3.4, 2.2, 0.17, ramp[i], zo=2 + i * 0.01, lw=0.25)
    ptop = s.p(0, 0, 12 * 0.24 + 0.17); pbot = s.p(0, 0, 0)
    T(pbot[0] - 0.08, pbot[1] + 0.02, "L0", ha="right", va="center"); T(ptop[0] - 0.08, ptop[1] - 0.04, "L12", ha="right", va="center")
    T(x0 + 0.70, y0 + 0.86, "wav2vec 2.0\nHuBERT, WavLM\n13 layers each", ha="center", va="top", linespacing=1.15, fontweight="bold")
    s = Scene(ax, x0 + 1.78, y0 + 1.30, 0.19); s.box(0, 0, 0, 1.7, 1.7, 1.7, C["purple"], zo=3)
    T(x0 + 1.82, y0 + 0.86, "Praat (12)\n+ MFCC (26)\nhand-crafted", ha="center", va="top", linespacing=1.15, fontweight="bold")
    # ---------- 5 leave-one-corpus-out ----------
    x0, y0 = org[5]
    s = Scene(ax, x0 + 0.34, y0 + 1.62, 0.175)
    items = [(0, 0, "SVD", C["teal"], True), (2.0, -2.0, "VOICED", C["amber"], False), (4.0, -4.0, "PVQD\n44k", C["purple"], False), (6.0, -6.0, "PVQD\nPT", "#9C86C9", False)]
    for cx, cy, name, col, held in items:
        z = 0.9 if held else 0.0
        if held:
            ax.add_patch(Polygon([s.p(cx, cy, 0), s.p(cx + 1.3, cy, 0), s.p(cx + 1.3, cy + 1.3, 0), s.p(cx, cy + 1.3, 0)], closed=True, fc=(0, 0, 0, 0.14), ec="#888", lw=0.5, ls=(0, (3, 2)), zorder=1.9))
        s.box(cx, cy, z, 1.3, 1.3, 1.3, col, zo=3 - cx * 0.01, lw=0.8 if held else 0.35)
        px, _ = s.p(cx + 0.65, cy + 0.65, 0)
        T(px, y0 + 1.62 - 0.40, name, ha="center", va="top", linespacing=1.1)
    hx, hy = s.p(0.65, 0.65, 0.9 + 1.3)
    T(hx, hy + 0.08, "held out (test)", ha="center", va="bottom", fontweight="bold", color=C["vermilion"])
    T(x0 + W / 2, y0 + 0.12, "Train on the other corpora, test on the\nheld-out one; layer chosen without it", ha="center", va="bottom", color="#444", linespacing=1.15)
    px2, _ = s.p(2.65, -1.35, 0); px4, _ = s.p(6.65, -5.35, 0)
    T((px2 + px4) / 2, y0 + 0.84, "training corpora", ha="center", va="top", color="#444")
    # ---------- 6 outcome ----------
    x0, y0 = org[6]
    d = pd.read_csv(f"{res_dir}/loco_summary_bl8k.csv"); d = d[d.target == "macro"].set_index("row")
    rows = [("age_sex", "Age+\nsex", C["grey"]), ("praat", "Praat", C["purple"]), ("praat+mfcc", "Praat+\nMFCC", "#9C86C9"), ("SSL any (selected)", "SSL\nselected", C["green"])]
    k, Hs, base_y = 0.165, 6.0, y0 + 1.12
    s = Scene(ax, x0 + 0.52, base_y, k)
    for yv, lab in [(0.5, "0.5"), (1.0, "1.0")]:
        yy = base_y + k * Hs * yv
        ax.plot([x0 + 0.34, x0 + W - 0.10], [yy] * 2, color="#9AA0A8", lw=0.5, ls=(0, (3, 2)), zorder=1)
        T(x0 + 0.30, yy, lab, ha="right", va="center", color="#555")
    for i, (key, lab, col) in enumerate(rows):
        r = d.loc[key]; cx, cy = i * 1.75, -i * 1.75
        s.box(cx, cy, 0, 1.0, 1.0, r.auc_mean * Hs, col, zo=3 - i * 0.01)
        tx, ty = s.p(cx + 0.5, cy + 0.5, r.auc_mean * Hs)
        lo, hi = s.p(cx + 0.5, cy + 0.5, r.lo * Hs)[1], s.p(cx + 0.5, cy + 0.5, r.hi * Hs)[1]
        for a, b, c_ in [(tx, tx, (lo, hi)), (tx - 0.04, tx + 0.04, (hi, hi)), (tx - 0.04, tx + 0.04, (lo, lo))]:
            ax.plot([a, b], list(c_), color=C["ink"], lw=0.8, zorder=6)
        T(tx, hi + 0.04, f"{r.auc_mean:.2f}", ha="center", va="bottom", fontweight="bold", zorder=7)
        px, _ = s.p(cx + 0.5, cy + 0.5, 0)
        T(px, base_y - 0.22, lab, ha="center", va="top", linespacing=1.1)
    T(x0 + W / 2, y0 + 0.12, "Bars: mean AUC over 3 corpora\nWhiskers: 95% CI; dashed: chance", ha="center", va="bottom", color="#444", linespacing=1.15)
    # ---------- flow arrows ----------
    mid = lambda a, b: (a + b) / 2
    for (xa, xb, yy) in [(X[0] + W - 0.02, X[1] + 0.02, Y[0] + H / 2), (X[1] + W - 0.02, X[2] + 0.02, Y[0] + H / 2),
                         (X[0] + W - 0.02, X[1] + 0.02, Y[1] + H / 2), (X[1] + W - 0.02, X[2] + 0.02, Y[1] + H / 2)]:
        ax.annotate("", xy=(xb, yy), xytext=(xa, yy), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=C["ink"], mutation_scale=8, shrinkA=0, shrinkB=0), zorder=8)
    yb = Y[0] - G / 2
    ax.plot([X[2] + W / 2, X[2] + W / 2, X[0] + W / 2], [Y[0], yb, yb], color=C["ink"], lw=1.0, zorder=8, solid_capstyle="round")
    ax.annotate("", xy=(X[0] + W / 2, Y[1] + H + 0.0), xytext=(X[0] + W / 2, yb), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=C["ink"], mutation_scale=8, shrinkA=0, shrinkB=0), zorder=8)
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.04)
    return fig

if __name__ == "__main__":
    build()
