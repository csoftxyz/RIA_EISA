#!/usr/bin/env python3
"""make_frame_audit_figure.py -- Fig. 8: theory audit behind the floor.
(a) toy threshold matching: one-loop scale band vs C2 and the actual two-loop shift;
(b) real QCD top-threshold decoupling: one-loop continuity band vs known 2-loop constant shift;
(c) frame-conversion ladder vs the empirical plug-in floor.
Writes figures/fig_frame_audit.{pdf,png}."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 8.2, "axes.labelsize": 8.2, "xtick.labelsize": 7.4,
                     "ytick.labelsize": 7.4, "legend.fontsize": 6.8, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "savefig.bbox": "tight", "savefig.dpi": 220})
D = json.load(open(os.path.join(ROOT, "outputs", "theory_frame_audit.json")))
T = D["toy"]; Q = D["qcd_decoupling"]; L = D["ladder"]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.45, 2.75), gridspec_kw={"width_ratios": [1, 0.85, 1.25]})

# (a) toy
c2 = np.linspace(0, 1.05, 200)
slope = T["two_loop_shift_pct"] / T["C2_toy"]
sh = slope * c2
ax1.plot(c2, sh, "-", color="#1f5fa8", lw=1.5, label=r"two-loop shift")
ax1.axhline(T["one_loop_band_pct"], color="#c0392b", ls="--", lw=1.2, label=r"one-loop $\mu_m$ band")
ax1.axvline(T["C2_star"], color="#555555", ls=":", lw=0.9)
ax1.plot([T["C2_toy"]], [T["two_loop_shift_pct"]], "o", ms=4.5, color="#1f5fa8", zorder=5)
ax1.annotate(r"$C_2=0.5$: $%.2f\%%$" % T["two_loop_shift_pct"], xy=(T["C2_toy"], T["two_loop_shift_pct"]),
             xytext=(0.42, 4.05), fontsize=6.6, arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444"))
ax1.annotate(r"$C_2^{*}=%.3f$" % T["C2_star"], xy=(T["C2_star"], T["one_loop_band_pct"]),
             xytext=(0.21, 2.05), fontsize=6.6, arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444"))
ax1.set_xlim(0, 1.05); ax1.set_ylim(0, 5.8)
ax1.set_xlabel(r"two-loop coefficient $C_2$")
ax1.set_ylabel("shift of $\\alpha_s(M_Z)$ [%]")
ax1.set_title("(a) Toy matching: band blind to $C_2$", loc="left", fontsize=8.8)
ax1.grid(alpha=0.2, lw=0.5); ax1.legend(loc="upper left", frameon=False, handlelength=1.4)

# (b) real QCD decoupling
vals = [Q["one_loop_band_pct"], abs(Q["delta_const_pct"])]
cols = ["#c0392b", "#1f5fa8"]
bars = ax2.bar([0, 1], vals, color=cols, width=0.58, edgecolor="none")
ax2.set_yscale("log"); ax2.set_ylim(5e-3, 5)
ax2.set_xticks([0, 1]); ax2.set_xticklabels(["1-loop\nband", "2-loop\nconst. $11/72$"], fontsize=6.8)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width() / 2, v * 1.25, ("%.3f%%" if v > 0.1 else "%.4f%%") % v,
             ha="center", va="bottom", fontsize=6.6)
ax2.set_ylabel("relative shift of $\\alpha_s$ [%]")
ax2.set_title("(b) QCD top threshold: band/|shift| = %.0f" % Q["band_over_shift"], loc="left", fontsize=8.8)
ax2.grid(axis="y", alpha=0.2, lw=0.5, which="both")

# (c) ladder
items = [
    ("$2L\\to3L$ at 1 TeV", abs(L["d32_1TeV_pct"]), "#7f8c8d"),
    ("$(\\alpha_s/\\pi)^2$", 100 * L["alpha_s_over_pi_sq"], "#7f8c8d"),
    ("plug-in floor 2024 (non-lat.)", 0.55, "#d97706"),
    ("plug-in floor 2026 (non-lat.)", 0.65, "#d97706"),
    ("$n_f$: 6 $\\to$ 5 at $M_Z$", abs(L["nf_6_to_5_at_MZ_pct"]), "#1f5fa8"),
    ("$1L\\to2L$ at 1 TeV", abs(L["d21_1TeV_pct"]), "#1f5fa8"),
    ("$1L\\to2L$ down to $M_Z$", abs(L["d21_down_MZ_pct"]), "#1f5fa8"),
    ("$\\alpha_s(M_Z)/\\pi$", 100 * L["alpha_s_over_pi"], "#95a5a6"),
]
ys = np.arange(len(items))[::-1]
x = [abs(v) for _, v, _ in items]
ax3.barh(ys, x, color=[c for _, _, c in items], height=0.62)
ax3.set_yticks(ys); ax3.set_yticklabels([n for n, _, _ in items], fontsize=6.6)
ax3.set_xscale("log"); ax3.set_xlim(0.025, 8)
for y, v in zip(ys, x):
    ax3.text(v * 1.12, y, ("%.3f%%" if v < 0.1 else "%.2f%%") % v, va="center", fontsize=6.2)
ax3.set_xlabel("magnitude of frame conversion [%]")
ax3.set_title("(c) Known conversions vs measured floor", loc="left", fontsize=8.8)
ax3.grid(axis="x", alpha=0.2, lw=0.5, which="both")

fig.tight_layout(w_pad=1.1)
fig.savefig(os.path.join(ROOT, "figures", "fig_frame_audit.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "fig_frame_audit.png"))
print("wrote figures/fig_frame_audit.pdf/png")