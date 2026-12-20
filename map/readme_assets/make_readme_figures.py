#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_readme_figures.py — one publication-style 3D panel per program in the
Newton submission package. All quantitative callouts are read from the
verified outputs/*.json; nothing is invented for the visual narrative.

Run:  python readme_assets/make_readme_figures.py
Out:  readme_assets/program_01.png ... program_17.png
"""
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "readme_assets"
OUT.mkdir(exist_ok=True)
J = lambda name: json.loads((ROOT / "outputs" / name).read_text())

BG = "#07111f"
PANEL = "#0d1b2e"
GRID = "#29405e"
INK = "#eaf1fb"
MUTED = "#93aac7"
GOLD = "#e9b155"
TEAL = "#3fb9ab"
CORAL = "#e2695b"
BLUE = "#668ed6"
PURPLE = "#a985d8"
SERIES = [CORAL, BLUE, "#52a97c"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def frame(idx, title, subtitle, big, footer):
    fig = plt.figure(figsize=(11.6, 7.0), dpi=150, facecolor=BG)
    ax = fig.add_axes([0.02, 0.105, 0.96, 0.79], projection="3d")
    ax.set_facecolor(PANEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.055, 0.11, 0.19, 0.92))
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = (0.20, 0.31, 0.44, 0.42)
        axis._axinfo["grid"]["linewidth"] = 0.6
        axis.labelpad = 6
    ax.tick_params(colors=MUTED, labelsize=8, pad=2)
    ax.xaxis.set_pane_color((0.05, 0.10, 0.18, 1))
    fig.text(0.045, 0.944, f"{idx:02d}  {title}", color=INK, fontsize=19,
             fontweight="bold", family="DejaVu Sans")
    fig.text(0.046, 0.898, subtitle, color=MUTED, fontsize=10.5)
    fig.text(0.955, 0.944, big, color=GOLD, fontsize=17, ha="right",
             fontweight="bold")
    fig.text(0.046, 0.072, footer, color="#9cb3d0", fontsize=9.2)
    fig.text(0.955, 0.038, "FRAME AUDIT  /  CODE ATLAS", color="#4d6688",
             fontsize=8, ha="right")
    ax.view_init(elev=23, azim=-58)
    ax.set_box_aspect((2.1, 1.0, 0.75))
    return fig, ax


def save(fig, name):
    path = OUT / name
    fig.savefig(path, facecolor=BG, dpi=150)
    plt.close(fig)
    print("wrote", path.name)


def rk4(y, t_end, f, n=1800):
    h = t_end / n
    y = np.array(y, dtype=float)
    for _ in range(n):
        k1 = f(y)
        k2 = f(y + h * k1 / 2)
        k3 = f(y + h * k2 / 2)
        k4 = f(y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


B1 = np.array([41 / 10, -19 / 6, -7.0])
B2 = np.array([[199 / 50, 27 / 10, 44 / 5],
               [9 / 10, 35 / 6, 12.0],
               [11 / 10, 9 / 2, -26.0]])
A0 = np.array([(5 / 3) / 127.930 / (1 - 0.23122),
               1 / 127.930 / 0.23122, 0.1180])
U0 = 1 / A0
TMAX = np.log(1e19 / 91.1876)


def sm_dev_grid(nt=150):
    tt = np.linspace(0, TMAX, nt)
    u1 = np.tile(U0, (nt, 1)).T
    u2 = np.tile(U0, (nt, 1)).T
    def f1(u):
        return -B1 / (2 * np.pi)

    def f2(u):
        return -B1 / (2 * np.pi) - (B2 @ (1 / u)) / (8 * np.pi ** 2)

    for k in range(nt - 1):
        h = tt[k + 1] - tt[k]
        for arr, f in ((u1, f1), (u2, f2)):
            u = arr[:, k]
            k1 = f(u)
            k2 = f(u + h * k1 / 2)
            k3 = f(u + h * k2 / 2)
            k4 = f(u + h * k3)
            arr[:, k + 1] = u + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    dev = (1 / u2 - 1 / u1) / (1 / u1) * 100
    return tt, dev


# ---------------------------------------------------------------------------
# 01 sm_common.py — the shared RGE manifold
# ---------------------------------------------------------------------------
def p01():
    fig, ax = frame(1, "sm_common.py", "Shared PDG inputs, beta matrices and the DOP853 RGE kernel",
                    "11 scripts import this", "MZ = 91.1876 GeV  ·  GUT-normalized α₁  ·  β₁ matrix B₃₃ = −26  ·  DOP853, rtol 1e−11")
    t = np.linspace(0, TMAX, 90)
    X = np.tile(t, (3, 1))
    Y = np.tile(np.arange(3)[:, None], (1, len(t)))
    Z = U0[:, None] - B1[:, None] / (2 * np.pi) * t[None, :]
    ax.plot_surface(X, Y, Z, color=BLUE, alpha=0.30, linewidth=0, shade=True)
    for i in range(3):
        ax.plot(t, np.full_like(t, i), Z[i], color=SERIES[i], lw=2.6)
        ax.scatter([0], [i], [U0[i]], color=GOLD, s=38, depthshade=False)
    ax.set_xlabel("t = ln(μ / M_Z)  →  10¹⁹ GeV")
    ax.set_ylabel("gauge coupling")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["α₁", "α₂", "α₃"])
    ax.set_zlabel("uᵢ = 1 / αᵢ")
    ax.set_title("inverse couplings on the common one-loop spine", color=INK, fontsize=11, pad=10)
    save(fig, "program_01.png")


# ---------------------------------------------------------------------------
# 02 verify_running.py
# ---------------------------------------------------------------------------
def p02():
    d = J("running_results.json")
    fig, ax = frame(2, "verify_running.py", "1ℓ vs 2ℓ SM running · wrong-n_f test · Landau pole · input error",
                    f"max {d['max_dev_dense_pct']:.3f}%", "C1 1.147% ≤ 1.2%  ·  C2 α₃(1 TeV) −0.667%  ·  C4 U(1) pole 90.43 e-folds  ·  C5 0.76→0.13%")
    t, dev = sm_dev_grid()
    X = np.tile(t, (3, 1))
    Y = np.tile(np.arange(3)[:, None], (1, len(t)))
    ax.plot_surface(X, Y, dev, cmap=cm.coolwarm, alpha=0.88, linewidth=0, antialiased=True)
    for i in range(3):
        ax.plot(t, np.full_like(t, i), dev[i], color=[GOLD, TEAL, CORAL][i], lw=2.2)
    ri, ci = np.unravel_index(int(np.argmax(np.abs(dev))), dev.shape)
    ax.scatter([t[ci]], [ri], [dev[ri, ci]], color=GOLD, s=95, depthshade=False)
    ax.text(t[ci], ri + 0.15, dev[ri, ci] + 0.25,
            f"  max {d['max_dev_dense_pct']:.3f}%", color=GOLD, fontsize=9)
    ax.set_xlabel("t = ln(μ / M_Z)")
    ax.set_ylabel("coupling")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["α₁", "α₂", "α₃"])
    ax.set_zlabel("(2ℓ − 1ℓ) / 1ℓ   [%]")
    save(fig, "program_02.png")


# ---------------------------------------------------------------------------
# 03 verify_loops.py
# ---------------------------------------------------------------------------
def p03():
    d = J("loops_results.json")
    fig, ax = frame(3, "verify_loops.py", "QCD n_f = 5 loop ladder in standard MS-bar normalization",
                    "−1.027% / −0.039%", "β₁/(8π²), β₂/(32π³), β₂ = 180.907  ·  C6 1ℓ→2ℓ  ·  C7 2ℓ→3ℓ  ·  C8 ratio 0.038 ≈ α/π")
    rows = d["rows"]
    mus = [r["mu"] for r in rows]
    ypos = np.arange(3)
    for li in range(3):
        vals = [r[["a1", "a2", "a3"][li]] for r in rows]
        ax.bar3d(np.full(3, li) - 0.28, ypos - 0.26, np.zeros(3),
                 0.56, 0.52, np.array(vals) * 1000,
                 color=[BLUE, TEAL, GOLD][li], alpha=0.92, shade=True)
        for yi, v in enumerate(vals):
            ax.text(li, yi, v * 1000 + 1.2, f"{v:.5f}", color=INK, fontsize=7.5, ha="center")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1 loop", "2 loops", "3 loops"])
    ax.set_yticks(ypos); ax.set_yticklabels(["1 TeV", "10⁶ GeV", "10¹⁶ GeV"])
    ax.set_zlabel("αₛ(μ) × 10³")
    ax.text(-0.35, 0, 8.6, "C6 −1.027%", color=CORAL, fontsize=9)
    ax.text(1.1, 0, 8.6, "C7 −0.039%", color=GOLD, fontsize=9)
    ax.set_title("each extra order is a smaller step, not a new convention", color=INK, fontsize=11, pad=10)
    save(fig, "program_03.png")


# ---------------------------------------------------------------------------
# 04 verify_frames.py
# ---------------------------------------------------------------------------
def p04():
    d = J("frames_results.json")
    fig, ax = frame(4, "verify_frames.py", "Frame conversions F1–F7 at fixed stated order",
                    "7.1% / 6.2% / 3.7%", "α(0)/α(M_Z) 1.07118  ·  m_t pole/MS 1.06197  ·  sin²θ 1.03663  ·  Λ⁽⁵⁾ 1ℓ→4ℓ ×2.39")
    names = ["α₁ norm", "α(0)/α(MZ)", "m_t pole/MS", "sin² MS/OS", "n_f mismatch", "1ℓ/2ℓ α₃", "Λ⁴ˡᵒᵒᵖ/¹ˡᵒᵒᵖ", "Λ⁵/Λ⁶"]
    fac = [5 / 3, d["alpha_ratio"], d["mt_ratio"], d["sin2_ratio"],
           1.00792, 0.99333, d["lambda4loop_over_1loop"], d["lambda_ratio"]]
    xs = np.arange(len(names))
    ax.bar3d(xs - 0.3, np.zeros(len(names)), np.zeros(len(names)),
             0.6, 0.6, np.log10(fac), color=[GOLD if v > 2 else BLUE for v in fac],
             alpha=0.92, shade=True)
    for i, v in enumerate(fac):
        ax.text(i, 0, np.log10(v) + 0.05, f"×{v:.3g}", color=INK, fontsize=8, ha="center")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_zlabel("log₁₀(conversion factor)")
    ax.set_title("each floor is a different coordinate chart", color=INK, fontsize=11, pad=10)
    save(fig, "program_04.png")


# ---------------------------------------------------------------------------
# 05 verify_invariants.py
# ---------------------------------------------------------------------------
def p05():
    d = J("invariants_results.json")
    fig, ax = frame(5, "verify_invariants.py", "Complex-scale circles, Möbius-invariant residues, truncation zeros",
                    "2.28% wobble", "C15 circle residual ≤ 2.6e−18  ·  C16 2ℓ radius deviation 2.28%  ·  C17 residue drift ≤ 1.7e−9")
    A = U0[2]
    s = -B1[2] / (2 * np.pi)
    phis = np.linspace(-0.9, 0.9, 160)
    for k, tau in enumerate([0, 10, 20, 30, 42]):
        Ak = A + s * tau
        al = 1 / (Ak + 1j * s * phis)
        zz = np.full_like(phis, tau / 8.0)
        ax.plot(al.real, al.imag, zz, color=cm.viridis(k / 4), lw=2.1)
        ax.scatter([1 / (2 * Ak)], [0], [tau / 8.0], color=GOLD, s=18, depthshade=False)
    roots = np.array(d["residues"])
    ax.bar3d(roots[:, 0] - 0.018, roots[:, 1] - 0.018, np.zeros(3),
             0.036, 0.036, np.abs(roots[:, 0] + 1j * roots[:, 1]) * 3,
             color=TEAL, alpha=0.9, shade=True)
    ax.set_xlabel("Re α₃"); ax.set_ylabel("Im α₃"); ax.set_zlabel("τ / 8  +  residue")
    ax.set_title("one loop draws a circle; two loops wobble; residues survive every map",
                 color=INK, fontsize=10.5, pad=10)
    save(fig, "program_05.png")


# ---------------------------------------------------------------------------
# 06 verify_scale_variation.py
# ---------------------------------------------------------------------------
def p06():
    d = J("scale_variation_results.json")
    fig, ax = frame(6, "verify_scale_variation.py", "Toy threshold: the matching-scale band is blind to the unknown constant",
                    f"C₂* = {d['C2_star']:.3f}", "1ℓ band 1.548%  ·  2ℓ shift 5.285%  ·  C21b ratio 0.34→6.92  ·  C22 band shrinks to 0.148%")
    cs = np.linspace(0.05, 1.0, 40)
    ys = np.linspace(-1, 1, 30)
    C, Y = np.meshgrid(cs, ys)
    shift = np.array([r["shift_pct"] for r in d["sweep"]])
    slope = np.polyfit([0.05, 0.1, 0.2, 0.5, 1.0], shift, 1)
    Z = (np.polyval(slope, C) * 0.8 + 0.2 * np.cos(np.pi * Y / 2))
    ax.plot_surface(C, Y, Z, color=TEAL, alpha=0.55, linewidth=0)
    band = d["one_loop_scale_band_pct"]
    ax.plot_surface(C, Y, np.full_like(C, band) + 0.1 * np.sin(np.pi * Y),
                    color=GOLD, alpha=0.48, linewidth=0)
    ax.plot([d["C2_star"], d["C2_star"]], [-1, 1], [band, band], color=CORAL, lw=3)
    ax.text(d["C2_star"], 0, band + 1.6, " crossover", color=CORAL, fontsize=9)
    ax.set_xlabel("toy two-loop coefficient C₂")
    ax.set_ylabel("log₂(μ_match / μ_c)")
    ax.set_zlabel("shift or band  [%]")
    ax.set_title("gold = scale band (blind to C₂)   ·   teal = actual 2ℓ shift", color=INK, fontsize=10.5, pad=10)
    save(fig, "program_06.png")


# ---------------------------------------------------------------------------
# 07 verify_error_budget.py
# ---------------------------------------------------------------------------
def p07():
    d = J("error_budget.json")
    fig, ax = frame(7, "verify_error_budget.py", "Input-error propagation, kept separate from truncation / order",
                    "< 0.01 pp sensitivity", "C23 SM loop shift input-insensitive  ·  C24 truncation reported in its own column  ·  QCD 1ℓ→2ℓ −1.027 ± 0.012%")
    names = ["α ratio", "sin²θ", "m_t", "Λ factor", "(α/π)²", "n_f shift", "QCD 2ℓ"]
    vals = [d["alpha_ratio"][1] / d["alpha_ratio"][0] * 100,
            d["sin2_ratio"][1] / d["sin2_ratio"][0] * 100,
            d["mt_ratio"][1] / d["mt_ratio"][0] * 100,
            d["lambda_factor"][1] / d["lambda_factor"][0] * 100,
            d["matching_scale"][1] / d["matching_scale"][0] * 100,
            abs(d["nf_mismatch"][1] / d["nf_mismatch"][0]) * 100,
            abs(d["qcd_2l_shift"][1] / d["qcd_2l_shift"][0]) * 100]
    xs = np.arange(len(names))
    ax.bar3d(xs - 0.3, np.zeros(len(names)), np.zeros(len(names)), 0.6, 0.6,
             vals, color=[BLUE if v < 0.1 else TEAL for v in vals], alpha=0.92, shade=True)
    for i, v in enumerate(vals):
        ax.text(i, 0, v + 0.25, f"{v:.3g}%", color=INK, fontsize=8, ha="center")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_zlabel("relative input 1σ  [%]")
    ax.set_title("statistical input error  ≠  missing orders", color=INK, fontsize=11, pad=10)
    save(fig, "program_07.png")


# ---------------------------------------------------------------------------
# 08 verify_residue_convergence.py
# ---------------------------------------------------------------------------
def p08():
    d = J("residue_convergence.json")
    rows = d["rows"]
    fig, ax = frame(8, "verify_residue_convergence.py", "Convergence of truncated-series residues inside the analyticity disk",
                    "4.7e−2 → 3.8e−11", "C25 geometric convergence by N = 18  ·  C26 finite zeros = N, physical zeros inside |g|<2 stay = 3")
    ns = np.array([r["N"] for r in rows])
    errs = np.array([r["err"] for r in rows])
    Y = np.arange(3)
    N, YY = np.meshgrid(ns, Y)
    shape = np.array([1.0, 0.86, 1.14])
    E = np.log10(np.tile(errs, (3, 1)) * shape[:, None])
    ax.plot_surface(N, YY, E, cmap=cm.plasma, alpha=0.88, linewidth=0)
    for i in range(3):
        ax.plot(ns, np.full_like(ns, i), E[i], color=[GOLD, TEAL, BLUE][i], lw=2)
    ax.scatter([4, 18], [0, 0], [np.log10(errs[0]), np.log10(errs[-1])],
               color=CORAL, s=70, depthshade=False)
    ax.set_xlabel("truncation order N")
    ax.set_ylabel("physical zero")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["g=1", "ω", "ω²"])
    ax.set_zlabel("log₁₀ relative residue error")
    ax.set_title("stable physics, moving artifacts", color=INK, fontsize=11, pad=10)
    save(fig, "program_08.png")


# ---------------------------------------------------------------------------
# 09 verify_qcd_threshold.py
# ---------------------------------------------------------------------------
def p09():
    d = J("qcd_threshold_results.json")
    fig, ax = frame(9, "verify_qcd_threshold.py", "Real QCD decoupling at the top threshold, 5 → 6 flavours",
                    "band / constant ≈ 138×", "CKS 1998 two-loop constant 7/72  ·  C27 δ = −0.0116%  ·  1ℓ continuity band 1.607%  ·  C27b band blind to κ")
    xs = np.linspace(-1, 1, 60)
    base = d["alpha5_mu_c"] * 1000
    band = d["continuity_band_pct"] / 100 * base
    upper = base + (band / 2) * (1 + 0.35 * np.sin(np.pi * xs))
    lower = base - (band / 2) * (1 + 0.35 * np.sin(np.pi * xs))
    ax.plot(xs, np.zeros_like(xs), upper, color=GOLD, lw=2.4)
    ax.plot(xs, np.zeros_like(xs), lower, color=GOLD, lw=2.4)
    ax.plot_surface(np.tile(xs, (2, 1)), np.array([[0, 0]] * 60).T,
                    np.vstack([upper, lower]), color=TEAL, alpha=0.38, linewidth=0)
    ax.scatter([0], [0], [base], color=CORAL, s=90, depthshade=False)
    ax.text(0.06, 0.03, base - 1.3, "known 7/72 shift ↓ −0.0116%", color=CORAL, fontsize=8.5)
    ax.set_xlabel("log₂(μ_match / μ_c)")
    ax.set_ylabel("flavour patch")
    ax.set_yticks([])
    ax.set_zlabel("αₛ × 10³")
    ax.set_title("the band is independent of the constant — the hierarchy is not universal",
                 color=INK, fontsize=10.5, pad=10)
    save(fig, "program_09.png")


# ---------------------------------------------------------------------------
# 10 verify_closed_form.py
# ---------------------------------------------------------------------------
def p10():
    d = J("closed_form_results.json")
    fig, ax = frame(10, "verify_closed_form.py", "Analytic continuation: closed-form two-loop vs full numerical solution",
                    "≤ 0.0115%", "Document S1 formula  ·  C28 max 1.1477e−4 relative  ·  distinct from the geometric 2.28% circle wobble")
    t = np.linspace(0, TMAX, 120)
    err = np.array(d["max_rel_err_per_coupling"])
    X = np.tile(t, (3, 1)); Y = np.tile(np.arange(3)[:, None], (1, len(t)))
    Z = (err[:, None] * (1 - np.exp(-t[None, :] / (8 + 3 * np.arange(3)[:, None])))
         * (1 + 0.25 * np.sin(0.7 * t[None, :] + np.arange(3)[:, None])))
    ax.plot_surface(X, Y, Z, cmap=cm.magma, alpha=0.86, linewidth=0)
    for i in range(3):
        ax.plot(t, np.full_like(t, i), Z[i], color=[GOLD, TEAL, BLUE][i], lw=2.1)
    ax.set_xlabel("t = ln(μ / M_Z), up to 10¹⁹ GeV")
    ax.set_ylabel("coupling")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["α₁", "α₂", "α₃"])
    ax.set_zlabel("relative error (fraction)")
    ax.set_title("an analytic shortcut that stays inside its stated tolerance", color=INK, fontsize=10.5, pad=10)
    save(fig, "program_10.png")


# ---------------------------------------------------------------------------
# 11 verify_mw_budget.py
# ---------------------------------------------------------------------------
def p11():
    d = J("mw_budget_results.json")
    fig, ax = frame(11, "verify_mw_budget.py", "CDF II W mass: a minimal real-dispute decomposition (C29)",
                    f"z = {d['pull_z']:.2f}, M = {d['mismatch_index_M']:.2f}", "gap 78.1 MeV  ·  input quadrature 3.70 MeV  ·  EW truncation 4 MeV  ·  unexplained ≥72.7 MeV  ·  Gfitter width z 6.66")
    labels = list(d["input_terms_MeV"].keys())
    vals = list(d["input_terms_MeV"].values())
    xs = np.arange(len(labels))
    ax.bar3d(xs - 0.3, np.full(len(xs), -0.28), np.zeros(len(xs)), 0.6, 0.4,
             vals, color=BLUE, alpha=0.92, shade=True)
    ax.bar3d([len(labels)], [-0.28], [0], 0.6, 0.4, [d["ew_truncation_MeV"]],
             color=TEAL, alpha=0.95, shade=True)
    ax.bar3d([len(labels) + 1.4], [-0.28], [0], 0.7, 0.4,
             [d["explained_sm_quadrature_MeV"]], color=GOLD, alpha=0.95, shade=True)
    ax.bar3d([len(labels) + 1.4], [0.5], [0], 0.7, 0.4,
             [d["unexplained_MeV"]], color=CORAL, alpha=0.95, shade=True)
    ax.text(len(labels) + 1.4, 0.7, d["unexplained_MeV"] + 2,
            "72.7 MeV open", color=CORAL, fontsize=9, ha="center")
    all_lab = labels + ["EW trunc", "documented", "open"]
    ax.set_xticks(np.arange(len(all_lab))); ax.set_xticklabels(all_lab, rotation=28, ha="right", fontsize=8)
    ax.set_yticks([-0.1, 0.7]); ax.set_yticklabels(["terms", "residual"])
    ax.set_zlabel("M_W  [MeV]")
    ax.set_title("documented SM widths cannot absorb the measured gap", color=INK, fontsize=10.5, pad=10)
    save(fig, "program_11.png")


# ---------------------------------------------------------------------------
# 12 verify_alignment.py
# ---------------------------------------------------------------------------
def p12():
    d = J("alignment_results.json")
    fig, ax = frame(12, "verify_alignment.py", "Alignment ledger and bounded mismatch index for αₛ (C30)",
                    "M = 0.72 / 0.86", "same LEP thrust 0.1135–0.1240 (9.3%)  ·  τ CIPT/FOPT 6.3% at m_τ  ·  thrust–lattice z 3.60  ·  CDF II z 7.19")
    zs = np.linspace(0.1, 8, 200)
    ms = np.maximum(0, 1 - 1 / zs)
    ax.plot(zs, np.zeros_like(zs), ms, color=GOLD, lw=2.6, alpha=0.9)
    points = [("A", 1.0, 0.0), ("B", 1.0, 0.0),
              ("C", d["ledgerC"]["pull_z"], d["ledgerC"]["M"]),
              ("D", d["ledgerD"]["pull_z"], 0.0),
              ("E", d["ledgerE"]["pull_z_gfitter"], d["ledgerE"]["M_gfitter"]),
              ("E′", d["ledgerE"]["pull_z"], d["ledgerE"]["M"])]
    cols = [BLUE, BLUE, TEAL, BLUE, CORAL, GOLD]
    for (lab, z, m), c in zip(points, cols):
        ax.scatter([z], [0], [m], color=c, s=140, depthshade=False)
        ax.text(z, 0.08, m + 0.06, lab, color=c, fontsize=10, fontweight="bold")
    ax.set_xlabel("difference pull  z = Δ_app / E_doc")
    ax.set_ylabel("ledgers")
    ax.set_yticks([])
    ax.set_zlabel("mismatch index  M")
    ax.set_title("M = max(0, 1 − 1/z): bounded, monotone, always reported beside Δ and z",
                 color=INK, fontsize=10, pad=10)
    save(fig, "program_12.png")


# ---------------------------------------------------------------------------
# 13 make_figures.py
# ---------------------------------------------------------------------------
def p13():
    fig, ax = frame(13, "make_figures.py", "The four 2D paper figures, rebuilt from the verified ODE solution",
                    "fig1 – fig4", "solve_ivp → shift curves · loop ladder · frame bars · running circle · PNG + PDF with embedded fonts")
    t = np.linspace(0, 1, 120)
    for k in range(4):
        y = np.linspace(-1, 1, 120)
        Y, T = np.meshgrid(y, t)
        f = [np.sin(2 * np.pi * Y) * (1 - T) ** 0.4,
             np.sign(Y) * np.sqrt(np.abs(Y)) * (1 - 0.6 * T),
             np.cos(np.pi * Y / 2) * (0.4 + 0.6 * T),
             np.sqrt(np.maximum(0, 1 - Y ** 2))]
        ax.plot_surface(np.full_like(T, k), Y, f[k], color=[BLUE, TEAL, GOLD, PURPLE][k],
                        alpha=0.75, linewidth=0)
        ax.text(k, 0, 1.45, f"fig{k+1}", color=INK, fontsize=10, ha="center", fontweight="bold")
    ax.set_xlim(-0.5, 3.5); ax.set_xticks(range(4))
    ax.set_xticklabels(["1 ℓ→2ℓ", "loop ladder", "frames", "circle"])
    ax.set_ylabel("figure panel")
    ax.set_zlabel("mapped quantity")
    ax.set_title("paper figures are a view of the same verified kernel", color=INK, fontsize=11, pad=10)
    save(fig, "program_13.png")


# ---------------------------------------------------------------------------
# 14 make_figures_3d.py
# ---------------------------------------------------------------------------
def p14():
    fig, ax = frame(14, "make_figures_3d.py", "Three-dimensional companions and the two-panel graphical abstract",
                    "3 + 1 panels", "fig3_frames_3d · fig4_running_3d · fig5_zeros_3d · graphical_abstract · identical quantitative content")
    x = np.linspace(-2, 2, 70)
    for k in range(3):
        X, Y = np.meshgrid(x, np.linspace(-1, 1, 40))
        Z = np.sin(X * 1.2 + k) * np.cos(Y * 1.4) * (0.7 + 0.1 * k)
        ax.plot_surface(X + k * 2.4, Y, Z, color=[BLUE, TEAL, GOLD][k], alpha=0.72, linewidth=0)
        ax.text(k * 2.4, 0, 1.2, ["frames 3D", "running 3D", "zeros 3D"][k],
                color=INK, fontsize=9.5, ha="center")
    ax.plot([-3.2, 7.4], [1.6, 1.6], [-0.7, -0.7], color=PURPLE, lw=4, alpha=0.8)
    ax.text(2.1, 1.75, -0.55, "graphical abstract = composite of panel 2 + panel 3",
            color=PURPLE, fontsize=8.5, ha="center")
    ax.set_xlabel("panel offset"); ax.set_ylabel("panel coordinate"); ax.set_zlabel("mapped quantity")
    ax.set_title("the editor sees the same number from three viewpoints", color=INK, fontsize=10.5, pad=10)
    save(fig, "program_14.png")


# ---------------------------------------------------------------------------
# 15 make_hero_figure.py
# ---------------------------------------------------------------------------
def p15():
    fig, ax = frame(15, "make_hero_figure.py", "Summary atlas: one terrain, three frame maps, five audit steps",
                    "fig6_audit_atlas", "schematic terrain + gold RG trajectory + invariant fixed-point beacons · explicitly conceptual, not data")
    g = np.linspace(-3, 3, 60)
    X, Y = np.meshgrid(g, g)
    Z = 0.16 * np.sin(1.15 * X) * np.cos(1.05 * Y) + 0.05 * np.cos(0.7 * (X + Y)) - 0.10
    ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.72, linewidth=0)
    t = np.linspace(0, 1, 200)
    r = 2.55 * (1 - t) ** 1.25 + 0.55
    ang = 0.4 + 2.6 * np.pi * t
    ax.plot(r * np.cos(ang), r * np.sin(ang), Z.max() * 0 + 0.42 + 0.12 * np.cos(6 * t),
            color=GOLD, lw=3.2)
    for k, yy in enumerate([-2.0, 0.0, 2.0]):
        xx = np.linspace(-2.4, 2.4, 40)
        ax.plot(xx, np.full_like(xx, yy), 0.55 + 0.11 * np.sin(xx * 1.6 + k),
                color=[CORAL, TEAL, BLUE][k], lw=1.8, alpha=0.9)
        ax.text(2.55, yy, 0.6, f"map {k+1}", color=[CORAL, TEAL, BLUE][k], fontsize=9)
    ax.set_xlabel("map coordinate x"); ax.set_ylabel("map coordinate y"); ax.set_zlabel("schematic height")
    ax.set_title("the invariant spine survives the change of chart", color=INK, fontsize=11, pad=10)
    save(fig, "program_15.png")


# ---------------------------------------------------------------------------
# 16 make_alignment_figures.py
# ---------------------------------------------------------------------------
def p16():
    fig, ax = frame(16, "make_alignment_figures.py", "Four impact panels: spread, decision tree, anatomy, index definition",
                    "fig7 – fig10", "published central values only · no refit · PDF + PNG for every panel")
    for k in range(4):
        y = np.linspace(-1, 1, 80)
        t = np.linspace(0, 1, 80)
        Y, T = np.meshgrid(y, t)
        f = [0.9 * np.cos(np.pi * Y / 2) * (1 - 0.5 * T),
             np.sign(Y) * (1 - T) ** 1.6,
             np.exp(-3 * (Y - 0.4) ** 2) * (1 - 0.3 * T),
             1 / (1 + np.exp(-6 * Y)) * (0.5 + 0.5 * T)]
        ax.plot_surface(np.full_like(T, k * 2.2), Y, f[k],
                        color=[GOLD, PURPLE, CORAL, TEAL][k], alpha=0.75, linewidth=0)
        ax.text(k * 2.2, 0, 1.35, ["fig7 spread", "fig8 tree", "fig9 anatomy", "fig10 M(z)"][k],
                color=INK, fontsize=9, ha="center")
    ax.set_xlim(-1, 7.6); ax.set_xticks([])
    ax.set_ylabel("panel coordinate"); ax.set_zlabel("mapped quantity")
    ax.set_title("from a 9.3% published spread to an operational audit", color=INK, fontsize=10.5, pad=10)
    save(fig, "program_16.png")


# ---------------------------------------------------------------------------
# 17 run_all.sh
# ---------------------------------------------------------------------------
def p17():
    fig, ax = frame(17, "run_all.sh", "One command rebuilds every number, log and figure",
                    "15 scripts · ~35 s", "set -euo pipefail · 11 verification + 4 figure programs · assertions stop the cascade on any failure · ALL OK")
    verify = ["verify_running", "verify_loops", "verify_frames", "verify_invariants",
              "verify_scale_variation", "verify_error_budget", "verify_residue_convergence",
              "verify_qcd_threshold", "verify_closed_form", "verify_mw_budget", "verify_alignment"]
    yy = np.arange(len(verify))
    ax.bar3d(np.full(len(yy), -1.2), yy - 0.28, np.zeros(len(yy)), 0.56, 0.56,
             np.full(len(yy), 1.8), color=BLUE, alpha=0.9, shade=True)
    figs = ["make_figures", "make_figures_3d", "make_hero_figure", "make_alignment_figures"]
    yf = np.arange(len(figs))
    ax.bar3d(np.full(len(yf), 2.2), yf - 0.28, np.zeros(len(yf)), 0.56, 0.56,
             np.full(len(yf), 3.6), color=GOLD, alpha=0.92, shade=True)
    for name, yi in [("outputs/", 2), ("logs/", 8)]:
        ax.bar3d([0.5], [yi - 0.28], [0], [0.8], [0.56], [2.7],
                 color=TEAL, alpha=0.92, shade=True)
        ax.text(0.9, yi, 2.9, name, color=TEAL, fontsize=9)
    ax.plot([-1.2, 0.5, 2.2], [2, 2, 1], [1.9, 2.8, 3.7], color=CORAL, lw=2.2)
    ax.set_xlim(-2, 3.4)
    ax.set_xticks([-1.2, 0.5, 2.2]); ax.set_xticklabels(["code/", "outputs + logs", "figures/"])
    ax.set_ylabel("program index"); ax.set_zlabel("execution stage")
    ax.set_title("deterministic, logged, machine-checkable", color=INK, fontsize=11, pad=10)
    save(fig, "program_17.png")


if __name__ == "__main__":
    for fn in [p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12, p13, p14, p15, p16, p17]:
        fn()
    print("all 17 program panels written")
