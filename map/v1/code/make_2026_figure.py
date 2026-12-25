#!/usr/bin/env python3
"""
make_2026_figure.py -- Fig. 6: out-of-sample test on the PDG 2026 edition.
  (a) non-lattice convention floor in the 2024 and 2026 editions: plug-in value
      (diamond) and hierarchical posterior (median, 68%, 95%), with the 0.1% target;
  (b) within-family half-ranges s_c in 2024 vs 2026 (families ordered as in the
      Review); the EW family has a single entry in 2026 and no half-range.
Reads outputs/frame_average_results.json, outputs/theory_covariance_results.json
and outputs/pdg2026_results.json.  Writes figures/fig_pdg2026.{pdf,png}.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.2, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.0,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "savefig.bbox": "tight", "savefig.dpi": 220,
})

R24 = json.load(open(os.path.join(ROOT, "outputs", "frame_average_results.json")))
H24 = json.load(open(os.path.join(ROOT, "outputs", "theory_covariance_results.json")))
N26 = json.load(open(os.path.join(ROOT, "outputs", "pdg2026_results.json")))

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW"]
LBL = {"tau": r"$\tau$ decays" + "\n& low $Q^2$", "QQbar": r"$Q\bar{Q}$" + "\nbounds.",
       "PDF": "PDF\nfits", "jets": r"$e^+e^-$ jets" + "\n& shapes",
       "hadron": "hadron\ncolliders", "EW": "electro-\nweak"}
C24, C26 = "#1f5fa8", "#d97706"      # blue (2024), amber (2026)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05),
                               gridspec_kw={"width_ratios": [0.95, 1.35]})

# ---------------- (a) floor: 2024 vs 2026 ------------------------------------
P24 = H24["primary"]
plug24 = 1e3 * R24["floor_nonlattice"]["tot"]
plug26 = 1e3 * N26["floor_nonlattice"]["value"]
P26 = N26["primary"]
rows = [
    ("PDG 2024\n36 entries", plug24, P24["median"] * 1e3, P24["q16"] * 1e3, P24["q84"] * 1e3, P24["q975"] * 1e3, C24),
    ("PDG 2026\n37 entries", plug26, P26["median"] * 1e3, P26["q16"] * 1e3, P26["q84"] * 1e3, P26["q975"] * 1e3, C26),
]
x = np.arange(2)
for i, (lab, plug, med, q16, q84, q975, col) in enumerate(rows):
    # 95% interval (thin), 68% interval (thick), median (circle), plug-in (diamond)
    ax1.errorbar([i], [med], yerr=[[med - q16], [q975 - med]], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.2, capthick=0.9, alpha=0.9, zorder=3)
    ax1.plot([i, i], [q16, q84], color=col, lw=5.0, solid_capstyle="butt", alpha=0.35, zorder=2)
    ax1.plot([i], [med], "o", ms=6.0, color=col, mec="white", mew=0.8, zorder=4)
    ax1.plot([i], [plug], "D", ms=5.5, color="white", mec=col, mew=1.3, zorder=4)
    ax1.annotate("%.2f%%" % (plug / 1.18), (i, plug), xytext=(9, 1), textcoords="offset points",
                 ha="left", va="center", fontsize=6.9, color=col)
ax1.axhline(0.118, color="#c0392b", ls="--", lw=1.1)
ax1.text(1.28, 0.118, "target\n0.1%", color="#c0392b", fontsize=6.8, va="center", ha="left")
ax1.set_xticks(x); ax1.set_xticklabels([r[0] for r in rows])
ax1.set_xlim(-0.55, 1.95); ax1.set_ylim(0, 1.06)
ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_ylabel(r"non-lattice floor $\sigma_{\rm floor}$ ($10^{-3}$)")
ax1.set_title("(a) the floor one edition later", loc="left")
ax1.grid(axis="y", lw=0.35, alpha=0.35)
ax1.legend(handles=[
    Line2D([], [], marker="D", color="none", mfc="white", mec="#444444", mew=1.2, ms=5, label="plug-in floor at $s_c$"),
    Line2D([], [], marker="o", color="none", mfc="#444444", mec="white", ms=5.5, label="posterior median"),
    Line2D([], [], color="#444444", lw=4, alpha=0.35, label="68% interval (bar), 95% CL (whisker)"),
], loc="upper left", frameon=False, handlelength=1.4, borderaxespad=0.2)

# ---------------- (b) family half-ranges, 2024 vs 2026 ----------------------
x = np.arange(len(CATS)); w = 0.36
s24 = [1e3 * R24["spreads_half_range"][c] for c in CATS]
s26 = [1e3 * N26["spreads"][c] for c in CATS]
n24 = {"tau": 5, "QQbar": 6, "PDF": 7, "jets": 7, "hadron": 7, "EW": 3}
n26 = {"tau": 5, "QQbar": 6, "PDF": 7, "jets": 7, "hadron": 10, "EW": 1}
ax2.bar(x - w / 2, s24, w, color=C24, alpha=0.85, label="PDG 2024")
ax2.bar(x + w / 2, s26, w, color=C26, alpha=0.85, label="PDG 2026")
for i, c in enumerate(CATS):
    top = max(s24[i], s26[i])
    ax2.text(x[i], top + 0.10, "%d→%d" % (n24[c], n26[c]), ha="center", fontsize=6.6, color="#333333")
    if c == "EW":
        ax2.text(x[i] + w / 2, 0.10, "n=1\n(no $s_c$)", ha="center", va="bottom", fontsize=6.2, color="#7a4a00")
ax2.set_xticks(x); ax2.set_xticklabels([LBL[c] for c in CATS], fontsize=6.9)
ax2.set_ylabel(r"within-family half-range $s_c$ ($10^{-3}$)")
ax2.set_ylim(0, 3.25)
ax2.set_title("(b) where the method spread sits", loc="left")
ax2.grid(axis="y", lw=0.35, alpha=0.35)
ax2.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.2)

fig.tight_layout(w_pad=1.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "fig_pdg2026." + ext))
print("wrote", os.path.join("figures", "fig_pdg2026.pdf"),
      "| plug-in 2024 %.2f%%, 2026 %.2f%%; posterior median %.2f%% -> %.2f%%"
      % (100 * plug24 / 1.18, 100 * plug26 / 1.18, 100 * P24["median"] / 0.118, 100 * P26["median"] / 0.118))