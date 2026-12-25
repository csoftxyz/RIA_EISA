#!/usr/bin/env python3
"""
make_theorycov_figure.py -- figure for the hierarchical theory-covariance analysis
  fig_v2_theorycov.{pdf,png}
    (a) posterior CDF of the non-lattice convention floor, with the 0.1% target,
        the posterior median / 68% interval and the half-range plug-in value;
    (b) posterior of the family shared scales tau_f (median, 68%, 95%) compared
        with the half-ranges s_c and the data-only 95% CL profile limits.
Reads outputs/theory_covariance_results.json; recomputes the primary posterior
sample with the fixed seed of code/theory_covariance.py.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import theory_covariance as TC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.2,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "savefig.bbox": "tight", "savefig.dpi": 220,
})
CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW"]
CAT_LABEL = {"tau": r"$\tau$ decays & low $Q^2$", "QQbar": r"$Q\bar{Q}$ bound states",
             "PDF": "PDF fits", "jets": r"$e^+e^-$ jets & shapes", "hadron": "hadron colliders",
             "EW": "electroweak"}

R = json.load(open(os.path.join(ROOT, "outputs", "theory_covariance_results.json")))
P = R["primary"]
TC.data, TC.lat = TC.load()
S = TC.sample(TC.hn(TC.B_ANCHOR))          # same seed as the primary run


def cdf_xy(x):
    xs = np.sort(x)
    return xs, np.arange(1, len(xs) + 1) / len(xs)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15),
                               gridspec_kw={"width_ratios": [1.05, 1.15]})

# ---------------- (a) posterior CDF of the floor ----------------------------
xs, ys = cdf_xy(S["floor"] * 1e3)
ax1.plot(xs, ys, color="#1f5fa8", lw=1.6, label="posterior CDF")
ax1.axvspan(P["q16"] * 1e3, P["q84"] * 1e3, color="#9ecae1", alpha=0.45, lw=0)
ax1.axvline(0.118, color="#c0392b", ls="--", lw=1.2)
ax1.axvline(P["median"] * 1e3, color="#1f5fa8", lw=1.2)
ax1.axvline(P["floor_plug_nonlattice"] * 1e3, color="#555555", ls=":", lw=1.4)
ax1.set_xlim(0, 1.25); ax1.set_ylim(0, 1.02)
ax1.set_xlabel(r"non-lattice convention floor $\sigma_{\rm floor}$ ($10^{-3}$)")
ax1.set_ylabel("posterior probability")
ax1.text(0.03, 0.97, "median %.2f\n68%%: %.2f–%.2f\n95%% upper: %.2f" %
         (P["median"] * 1e3, P["q16"] * 1e3, P["q84"] * 1e3, P["q975"] * 1e3),
         fontsize=7.4, va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
h1 = [Line2D([], [], color="#1f5fa8", lw=1.6),
      Line2D([], [], color="#1f5fa8", lw=1.2),
      Line2D([], [], color="#9ecae1", lw=6, alpha=0.6),
      Line2D([], [], color="#555555", ls=":", lw=1.4),
      Line2D([], [], color="#c0392b", ls="--", lw=1.2)]
l1 = ["posterior CDF", "median", "68% interval", "plug-in $s_c$ (0.65)", "0.1% target"]
ax1.legend(h1, l1, loc="lower right", frameon=True, framealpha=0.9, edgecolor="none",
           fontsize=6.9, handlelength=1.5, borderpad=0.3)
ax1.set_title("(a) hierarchical floor posterior", loc="left")

# ---------------- (b) family scales tau_f ------------------------------------
y = np.arange(len(CATS))[::-1]
for k, c in enumerate(CATS):
    t = P["tau"][c]; lim = R["data_limits"][c]
    ax2.plot([t["q16"] * 1e3, t["q84"] * 1e3], [y[k], y[k]], color="#1f5fa8", lw=3.2, solid_capstyle="round")
    ax2.plot([t["q025"] * 1e3, t["q975"] * 1e3], [y[k], y[k]], color="#1f5fa8", lw=1.1)
    ax2.plot(t["median"] * 1e3, y[k], "o", ms=4.2, color="#1f5fa8", zorder=5)
    ax2.plot(t["half_range"] * 1e3, y[k], "D", ms=4.0, color="#d98c00", zorder=6)
    ax2.annotate("", xy=(lim["tau95"] * 1e3, y[k] + 0.30), xytext=(lim["half_range"] * 1e3, y[k] + 0.30),
                 arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0, shrinkA=0, shrinkB=0))
    ax2.plot(lim["tau95"] * 1e3, y[k] + 0.30, "|", ms=7, color="#777777", mew=1.2)
    ax2.plot(TC.B_ANCHOR[c] * 1e3, y[k] - 0.30, marker="v", ms=4.0, color="#2e8b57", zorder=6)
ax2.set_xscale("log")
ax2.set_xlim(3e-2, 3e1)      # units 10^-3
ax2.set_yticks(y); ax2.set_yticklabels([CAT_LABEL[c] for c in CATS], fontsize=7.6)
ax2.set_xlabel(r"shared scale $\tau_f$ ($10^{-3}$)")
ax2.set_ylim(-0.55, len(CATS) - 0.25)
ax2.set_title("(b) family scales (theory-anchored priors)", loc="left")
ax2.grid(axis="x", which="major", lw=0.4, alpha=0.35)
h2 = [Line2D([], [], color="#1f5fa8", lw=3.2), Line2D([], [], color="#d98c00", marker="D", ls="", ms=4),
      Line2D([], [], color="#2e8b57", marker="v", ls="", ms=4), Line2D([], [], color="#777777", marker="|", ls="", ms=7)]
ax2.legend(h2, ["posterior (median, 68%, 95%)", "half-range $s_c$", "prior scale $b_f$", "data-only 95% CL"],
           loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=6.6,
           handlelength=1.4, columnspacing=1.0, borderpad=0.2)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_v2_theorycov.pdf"))
fig.savefig(os.path.join(FIG, "fig_v2_theorycov.png"))
print("wrote fig_v2_theorycov.pdf/png")