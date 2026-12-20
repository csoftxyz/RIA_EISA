#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures_3d.py — three-dimensional figures and graphical abstract for the
Newton submission. Produces:
  fig3_frames_3d      3D bar landscape of frame-induced shifts (log height)
  fig4_running_3d     complex-scale running: one-loop circle surfaces stacked
                      along tau, two-loop trajectories as bold curves
  fig5_zeros_3d       truncation-zero constellation (Re g, Im g, N) with the
                      three physical zeros as stable pillars + convergence panel
  graphical_abstract  two-panel composite (running surfaces | zero pillars)
All quantitative content is identical to the 2D versions / verification logs.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.integrate import solve_ivp

from sm_common import (MZ, FIG, OUT, B1L, sm_alpha0, sm_rge, run_sm,
                       get_logger)

log = get_logger("make_figures_3d")
plt.rcParams.update({
    "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

COL = ["#d1495b", "#2c6fbb", "#2f9e6e"]
LAB = [r"$\alpha_1$", r"$\alpha_2$", r"$\alpha_3$"]
GOLD = "#e8a33d"


def style3d(ax):
    ax.xaxis.pane.set_facecolor((0.97, 0.97, 0.99, 1.0))
    ax.yaxis.pane.set_facecolor((0.97, 0.97, 0.99, 1.0))
    ax.zaxis.pane.set_facecolor((0.94, 0.94, 0.97, 1.0))
    ax.xaxis.pane.set_edgecolor("0.85")
    ax.yaxis.pane.set_edgecolor("0.85")
    ax.zaxis.pane.set_edgecolor("0.85")
    ax.grid(alpha=0.25, lw=0.4)
    try:
        ax.set_proj_type("persp")
    except Exception:
        pass


# ---------------------------------------------------------------- fig 3 (3D)
frames = json.load(open(os.path.join(OUT, "frames_results.json")))
items = [
    (r"$\alpha(0)/\alpha(M_Z)$", "F2/5/7", (frames["alpha_ratio"] - 1) * 100, "#7d5ba6"),
    (r"$m_t$ pole/MS", "F3", (frames["mt_ratio"] - 1) * 100, "#2c6fbb"),
    (r"$\sin^2\theta_W$", "F4", (frames["sin2_ratio"] - 1) * 100, "#2c6fbb"),
    (r"$\Lambda^{(5)}$ 1$\to$4$\ell$", "F5", (frames["lambda4loop_over_1loop"] - 1) * 100, "#e8a33d"),
    (r"$\Lambda^{(5)}/\Lambda^{(6)}$", "F5", (frames["lambda_ratio"] - 1) * 100, "#e8a33d"),
    (r"SM 1$\to$2$\ell$", "F6", 1.147, "#2f9e6e"),
    (r"$n_f$ mismatch", "F5", 0.792, "#e8a33d"),
]
vals = np.array([v for _, _, v, _ in items])
cols = [c for _, _, _, c in items]
fig = plt.figure(figsize=(7.4, 4.3))
ax = fig.add_subplot(111, projection="3d")
xpos = np.arange(len(items))
heights = np.log10(vals)
ax.bar3d(xpos - 0.32, np.zeros(len(items)), np.zeros(len(items)), 0.64, 0.64,
         heights, color=cols, alpha=0.92, shade=True, zsort="average")
# 1% reference plane at log10(1)=0
xx, yy = np.meshgrid(np.linspace(-0.6, len(items) - 0.4, 2), np.linspace(-0.2, 0.9, 2))
ax.plot_surface(xx, yy, np.zeros_like(xx), color="0.5", alpha=0.12)
for xi, (lab, cls, v, _) in zip(xpos, items):
    ax.text(xi, -0.35, np.log10(v) + 0.10, f"{v:.1f}%", ha="center",
            fontsize=8.4, color="0.15")
ax.set_ylim(-0.7, 0.9)
ax.set_xticks(xpos)
ax.set_xticklabels([str(k + 1) for k in range(len(items))], fontsize=9)
ax.set_yticks([])
ax.set_zlabel(r"$\log_{10}$(shift [%])")
ax.set_zlim(-0.3, 2.7)
ax.set_title("Frame-induced shifts are not error bars", pad=2)
legend_lines = [
    r"1  $\alpha(0)/\alpha(M_Z)$  (F2/F5/F7)",
    r"2  $m_t$ pole/$\overline{\rm MS}$  (F3)",
    r"3  $\sin^2\theta_W$ definition  (F4)",
    r"4  $\Lambda^{(5)}$: 1$\to$4 loops  (F5)",
    r"5  $\Lambda^{(5)}/\Lambda^{(6)}$  (F5)",
    r"6  SM 1$\to$2 loops  (F6)",
    r"7  $n_f$ mismatch  (F5)",
]
ax.text2D(0.02, 0.97, "\n".join(legend_lines), transform=ax.transAxes,
          va="top", ha="left", fontsize=7.8, linespacing=1.5,
          bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.8", alpha=0.9))
ax.view_init(elev=21, azim=-76)
style3d(ax)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_frames_3d.pdf"))
fig.savefig(os.path.join(FIG, "fig3_frames_3d.png"), dpi=220)
plt.close(fig)
log.info("fig3_frames_3d written")

# ---------------------------------------------------------------- fig 4 (3D)
# Couplings normalized by their M_Z values so all three circle families are
# visible on common axes (quantitative content unchanged).
a0 = sm_alpha0()
u0 = 1.0 / a0
s = -B1L / (2 * np.pi)
taus = np.linspace(0, 12, 61)
phis = np.linspace(-20, 20, 161)
T, P = np.meshgrid(taus, phis)


def running_scene(ax, tau_slices, ph_range, nph):
    for i in range(3):
        A = u0[i] + s[i] * T
        al = 1.0 / (A + 1j * s[i] * P) / a0[i]
        ax.plot_surface(al.real, al.imag, T, color=COL[i], alpha=0.30,
                        rstride=3, cstride=3, linewidth=0, antialiased=True,
                        shade=False)
        for tau0 in tau_slices:
            if tau0 == 0.0:
                y_start = np.asarray(u0, dtype=complex)
            else:
                _, uy = run_sm(u0, tau0, two_loop=True, npts=2)
                y_start = uy[:, -1]
            ph = np.linspace(-ph_range, ph_range, nph)
            zs = []
            for p in ph:
                sol = solve_ivp(lambda t_, y_: 1j * sm_rge(0.0, y_, True),
                                (0, p), y_start, rtol=1e-11, atol=1e-14,
                                method="DOP853")
                zs.append(1.0 / sol.y[0, -1] / a0[i])
            zs = np.array(zs)
            ax.plot(zs[i].real, zs[i].imag, np.full_like(ph, tau0),
                    color=COL[i], lw=2.2, alpha=0.95)


fig = plt.figure(figsize=(6.2, 5.0))
ax = fig.add_subplot(111, projection="3d")
running_scene(ax, [0.0, 4.0, 8.0], 2.0, 41)
ax.set_xlabel(r"$\mathrm{Re}\,\alpha/\alpha(M_Z)$")
ax.set_ylabel(r"$\mathrm{Im}\,\alpha/\alpha(M_Z)$")
ax.set_zlabel(r"$\tau=\ln(\mu/M_Z)$")
ax.set_title("One-loop circles stack into surfaces;\ntwo loops wrinkle them", pad=0)
ax.view_init(elev=16, azim=-58)
style3d(ax)
handles = [plt.Line2D([0], [0], color=c, lw=2.4, label=l) for c, l in zip(COL, LAB)]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.98),
          frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_running_3d.pdf"))
fig.savefig(os.path.join(FIG, "fig4_running_3d.png"), dpi=220)
plt.close(fig)
log.info("fig4_running_3d written")

# ---------------------------------------------------------------- fig 5 (3D)
g = sp.symbols("g")
beta_exact = (g ** 3 - 1) / (1 + sp.Rational(1, 5) * g)
roots_exact = np.array([1.0 + 0j, np.exp(2j * np.pi / 3), np.exp(4j * np.pi / 3)])
res_exact = np.array([(1 + 0.2 * z) / (3 * z ** 2) for z in roots_exact])
Ns = list(range(4, 19))
all_roots, errs = [], []
for N in Ns:
    ser = sp.series(beta_exact, g, 0, N + 1).removeO()
    coeffs = [complex(x) for x in sp.Poly(sp.expand(ser), g).all_coeffs()]
    rts = np.roots(coeffs)
    deg = len(coeffs) - 1
    dcoeffs = np.array([c0 * (deg - k) for k, c0 in enumerate(coeffs[:-1])])
    phys = np.array([rts[int(np.argmin(np.abs(rts - z)))] for z in roots_exact])
    res = 1.0 / np.polyval(dcoeffs, phys)
    errs.append(float(np.max(np.abs(res / res_exact - 1))))
    all_roots.append(rts)

fig = plt.figure(figsize=(7.6, 4.4))
ax = fig.add_subplot(121, projection="3d")
for N, rts in zip(Ns, all_roots):
    art = np.array([r for r in rts if np.min(np.abs(r - roots_exact)) > 0.05])
    ax.scatter(art.real, art.imag, np.full(len(art), N), s=7,
               color="#9aa7b8", alpha=0.55, depthshade=True)
    phys = np.array([rts[int(np.argmin(np.abs(rts - z)))] for z in roots_exact])
    ax.scatter(phys.real, phys.imag, np.full(3, N), s=26, color=GOLD,
               edgecolors="0.25", linewidths=0.3, depthshade=False)
for z in roots_exact:
    ax.plot([z.real, z.real], [z.imag, z.imag], [4, 18], color=GOLD,
            lw=1.6, alpha=0.85)
ax.set_xlabel(r"$\mathrm{Re}\,g$")
ax.set_ylabel(r"$\mathrm{Im}\,g$")
ax.set_zlabel(r"truncation order $N$")
ax.set_title("Artifact zeros scatter;\nthree physical zeros stand firm", pad=0, fontsize=9.5)
ax.view_init(elev=17, azim=-60)
style3d(ax)
ax2 = fig.add_subplot(122)
ax2.semilogy(Ns, errs, "o-", color="#2c6fbb", lw=1.7, ms=4.5)
ax2.set_xlabel(r"truncation order $N$")
ax2.set_ylabel("max relative residue error")
ax2.set_title("Residues converge geometrically", fontsize=9.5)
ax2.grid(alpha=0.25, lw=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
fig.subplots_adjust(left=0.01, right=0.99, wspace=0.62, top=0.86, bottom=0.10)
fig.savefig(os.path.join(FIG, "fig5_zeros_3d.pdf"))
fig.savefig(os.path.join(FIG, "fig5_zeros_3d.png"), dpi=220)
plt.close(fig)
log.info("fig5_zeros_3d written; err(N=18)=%.2e", errs[-1])

# ------------------------------------------------------- graphical abstract
fig = plt.figure(figsize=(9.6, 4.6))
ax = fig.add_subplot(121, projection="3d")
running_scene(ax, [0.0, 6.0], 2.0, 31)
ax.set_xlabel(r"$\mathrm{Re}\,\alpha/\alpha(M_Z)$")
ax.set_ylabel(r"$\mathrm{Im}\,\alpha/\alpha(M_Z)$")
ax.set_zlabel(r"$\tau$")
ax.set_title("A  Different maps of the same theory", fontsize=10, loc="left")
ax.view_init(elev=16, azim=-58)
style3d(ax)
axb = fig.add_subplot(122, projection="3d")
for N, rts in zip(Ns, all_roots):
    art = np.array([r for r in rts if np.min(np.abs(r - roots_exact)) > 0.05])
    axb.scatter(art.real, art.imag, np.full(len(art), N), s=6,
                color="#9aa7b8", alpha=0.5)
    phys = np.array([rts[int(np.argmin(np.abs(rts - z)))] for z in roots_exact])
    axb.scatter(phys.real, phys.imag, np.full(3, N), s=22, color=GOLD,
                edgecolors="0.25", linewidths=0.3, depthshade=False)
for z in roots_exact:
    axb.plot([z.real, z.real], [z.imag, z.imag], [4, 18], color=GOLD, lw=1.5)
axb.set_xlabel(r"$\mathrm{Re}\,g$")
axb.set_ylabel(r"$\mathrm{Im}\,g$")
axb.set_zlabel(r"$N$")
axb.set_title("B  Only invariants survive truncation", fontsize=10, loc="left")
axb.view_init(elev=17, azim=-60)
style3d(axb)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "graphical_abstract.pdf"))
fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=300)
plt.close(fig)
log.info("graphical_abstract written")
log.info("DONE make_figures_3d")