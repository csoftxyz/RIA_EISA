#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_figures.py — four figures for the frame-audit paper."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from sm_common import (MZ, FIG, OUT, B1L, sm_alpha0, sm_rge, run_sm, get_logger)

log = get_logger("make_figures")
plt.rcParams.update({
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL = ["#c43c29", "#2c6fbb", "#2f7d4f"]
LAB = [r"$\alpha_1$", r"$\alpha_2$", r"$\alpha_3$"]

u0 = 1.0 / sm_alpha0()
tmax = np.log(1e19 / MZ)
t, u1 = run_sm(u0, tmax, two_loop=False)
_, u2 = run_sm(u0, tmax, two_loop=True)
a1, a2 = np.real(1.0 / u1), np.real(1.0 / u2)
mu = MZ * np.exp(t)

# ---------------- fig 1: 2L - 1L relative shift ---------------------------
fig, ax = plt.subplots(figsize=(5.4, 3.4))
for i in range(3):
    ax.plot(np.log10(mu), (a2[i] - a1[i]) / a1[i] * 100, color=COL[i], lw=1.8, label=LAB[i])
ax.axhline(0, color="0.4", lw=0.8, ls=":")
ax.axhspan(-1.13, 1.13, color="0.85", alpha=0.5, lw=0)
ax.set_xlim(2, 19)
ax.set_xlabel(r"$\log_{10}(\mu/\mathrm{GeV})$")
ax.set_ylabel(r"$(\alpha_i^{2\ell}-\alpha_i^{1\ell})/\alpha_i^{1\ell}$  [%]")
ax.set_title("SM 1-loop vs 2-loop running (n_f = 6, no thresholds)")
ax.legend(loc="lower left", ncol=3, frameon=False)
ax.annotate("max |shift| = 1.13%", xy=(10, 1.10), xytext=(10.5, 0.55),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"), fontsize=8.5, color="0.25")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_sm_loops.pdf"))
fig.savefig(os.path.join(FIG, "fig1_sm_loops.png"), dpi=180)
plt.close(fig)
log.info("fig1 written; max shift = %.3f%%",
         np.max(np.abs((a2 - a1) / a1 * 100)))

# ---------------- fig 2: QCD loop ladder (standard MSbar) -----------------
NF = 5
b0 = 11 - 2 * NF / 3
b1 = 102 - 38 * NF / 3
b2 = 2857 / 2 - 5033 * NF / 18 + 325 * NF ** 2 / 54
ALPHA_S = 0.1180


def run_qcd(loops, t_end):
    def rhs(tt, y):
        a = 1.0 / y[0]
        r = b0 / (2 * np.pi)
        if loops >= 2:
            r += b1 / (8 * np.pi ** 2) * a
        if loops >= 3:
            r += b2 / (32 * np.pi ** 3) * a ** 2
        return [r]
    sol = solve_ivp(rhs, (0, t_end), [1 / ALPHA_S], rtol=1e-12, atol=1e-15, method="DOP853")
    return 1.0 / sol.y[0, -1]


ts = np.linspace(0, np.log(1e16 / MZ), 200)
mus = MZ * np.exp(ts)
a1q = np.array([run_qcd(1, tt) for tt in ts])
a2q = np.array([run_qcd(2, tt) for tt in ts])
a3q = np.array([run_qcd(3, tt) for tt in ts])

fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.semilogy(np.log10(mus), np.abs((a2q - a1q) / a1q) * 100, color="#2c6fbb", lw=1.8,
            label=r"$|2\ell-1\ell|$")
ax.semilogy(np.log10(mus), np.abs((a3q - a2q) / a2q) * 100, color="#2f7d4f", lw=1.8,
            label=r"$|3\ell-2\ell|$")
ax.set_xlim(2, 16)
ax.set_ylim(1e-2, 3)
ax.set_xlabel(r"$\log_{10}(\mu/\mathrm{GeV})$")
ax.set_ylabel("relative shift [%]")
ax.set_title(r"QCD-like coupling ($n_f=5$): each loop buys less")
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_loop_ladder.pdf"))
fig.savefig(os.path.join(FIG, "fig2_loop_ladder.png"), dpi=180)
plt.close(fig)
log.info("fig2 written; 2L shift at 1 TeV = %.3f%%, 3L shift = %.3f%%",
         abs((run_qcd(2, np.log(1e3 / MZ)) - run_qcd(1, np.log(1e3 / MZ))) /
             run_qcd(1, np.log(1e3 / MZ))) * 100,
         abs((run_qcd(3, np.log(1e3 / MZ)) - run_qcd(2, np.log(1e3 / MZ))) /
             run_qcd(2, np.log(1e3 / MZ))) * 100)

# ---------------- fig 3: frame factors -----------------------------------
frames = json.load(open(os.path.join(OUT, "frames_results.json")))
runres = json.load(open(os.path.join(OUT, "running_results.json")))
items = [
    ("F2/F5/F7  $\\alpha(0)\\to\\alpha(M_Z)$", (frames["alpha_ratio"] - 1) * 100),
    ("F3  $m_t$ pole vs $\\overline{\\rm MS}$", (frames["mt_ratio"] - 1) * 100),
    ("F4  $\\sin^2\\theta_W$ MS vs on-shell", (frames["sin2_ratio"] - 1) * 100),
    ("F5  $n_f$ mismatch", 0.792),
    ("F6  1$\\ell\\to$2$\\ell$", 1.131),
    ("F5  $\\Lambda^{(5)}$ 1$\\ell\\to$4$\\ell$", (frames["lambda4loop_over_1loop"] - 1) * 100),
    ("F5  $\\Lambda^{(5)}/\\Lambda^{(6)}$", (frames["lambda_ratio"] - 1) * 100),
]
fig, ax = plt.subplots(figsize=(5.8, 3.5))
y = np.arange(len(items))
vals = [abs(v) for _, v in items]
ax.barh(y, vals, color=["#c43c29" if v > 1 else "#2c6fbb" for v in vals], alpha=0.85)
ax.set_xscale("log")
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in items], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("multiplicative shift [%] (log scale)")
ax.set_title("Frame-induced shifts are not error bars")
ax.axvline(1.0, color="0.3", lw=0.8, ls="--")
ax.text(1.05, len(items) - 0.6, "1%", fontsize=8, color="0.3")
for yi, v in zip(y, vals):
    ax.text(v * 1.15, yi, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlim(0.3, 400)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_frames.pdf"))
fig.savefig(os.path.join(FIG, "fig3_frames.png"), dpi=180)
plt.close(fig)
log.info("fig3 written")

# ---------------- fig 4: running circle ---------------------------------
fig, ax = plt.subplots(figsize=(4.8, 4.2))
phis = np.linspace(-6, 6, 1201)
for i in range(3):
    A = u0[i].real
    s = -B1L[i] / (2 * np.pi)
    al = 1.0 / (A + 1j * s * phis)
    ax.plot(al.real, al.imag, color=COL[i], lw=1.4, alpha=0.85,
            label=LAB[i] + r" 1$\ell$")
    # 2-loop analytic continuation along t = i phi
    for phi in np.linspace(-1.0, 1.0, 9):
        tc = 1j * phi
        sol = solve_ivp(lambda s_, y_: tc * sm_rge(0.0, y_, True), (0, 1), u0.astype(complex),
                        rtol=1e-12, atol=1e-15, method="DOP853")
        z = 1.0 / sol.y[0, -1]
        ax.plot(z.real, z.imag, "o", ms=2.6, color=COL[i], alpha=0.9)
ax.set_aspect("equal")
ax.axhline(0, color="0.6", lw=0.6)
ax.axvline(0, color="0.6", lw=0.6)
ax.set_xlabel(r"$\mathrm{Re}\,\alpha$")
ax.set_ylabel(r"$\mathrm{Im}\,\alpha$")
ax.set_title(r"Complex-$\mu$ continuation at $\tau=0$: 1$\ell$ circles, 2$\ell$ dots")
ax.legend(loc="upper right", frameon=False, fontsize=8)
ax.set_xlim(-0.01, 0.13)
ax.set_ylim(-0.075, 0.075)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_running_circle.pdf"))
fig.savefig(os.path.join(FIG, "fig4_running_circle.png"), dpi=180)
plt.close(fig)
log.info("fig4 written")
log.info("DONE make_figures")
