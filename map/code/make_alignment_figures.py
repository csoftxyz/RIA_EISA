#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_alignment_figures.py — impact figure and audit decision tree.

  fig7_alignment      left: same LEP thrust data, six published maps
                      (envelope 0.1135-0.1240, 9.3% spread, identical data);
                      right: mismatch index M for four ledgers (C30).
  fig8_decision_tree  operational flowchart of the audit protocol.
  fig9_residual_anatomy  left: scale of the open thrust-lattice residual
                      against published method scales; right: formal CDF II
                      decomposition (ledger E) with pull z and index M.
  fig10_mismatch_definition  (a) apparent gap -> documented + residual M;
                      (b) how the nine layers enter E_doc; (c) bounded map M(z).

All numbers are the published values verified in verify_alignment.py (C30).
Outputs: figures/fig7_alignment.{pdf,png}, figures/fig8_decision_tree.{pdf,png},
         figures/fig9_residual_anatomy.{pdf,png},
         figures/fig10_mismatch_definition.{pdf,png}
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.linewidth": 0.8})

# ---------------------------------------------------------------------------
# Figure 7: impact figure
# ---------------------------------------------------------------------------
THRUST = [
    ("NNLO + MC hadronization",       0.1240, 0.0034, "#dd8a2b"),
    ("NLL + MC hadronization (a)",    0.1224, 0.0039, "#dd8a2b"),
    ("NLL + MC hadronization (b)",    0.1172, 0.0051, "#dd8a2b"),
    ("N$^3$LL + MC hadronization",    0.1172, 0.0021, "#4f74b5"),
    ("NLL + analytic coupling model", 0.1164, 0.0028, "#7a57b0"),
    ("N$^3$LL + R-gap, global fit",   0.1135, 0.0011, "#3c8a5b"),
]

fig = plt.figure(figsize=(12.4, 5.6), facecolor="white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0],
                      left=0.20, right=0.97, top=0.84, bottom=0.13,
                      wspace=0.28)
fig.suptitle("When 1% is just a different map", fontsize=15,
             fontweight="bold", y=0.965, color="#1f2a44")

# --- left: same-data thrust envelope --------------------------------------
ax = fig.add_subplot(gs[0, 0])
ys = np.arange(len(THRUST))[::-1]
ax.axvspan(0.1135, 0.1240, color="#f3d9a4", alpha=0.35, zorder=0)
for y, (label, v, e, c) in zip(ys, THRUST):
    ax.errorbar(v, y, xerr=e, fmt="o", color=c, ms=7,
                capsize=3, lw=1.6, zorder=3)
    ax.text(v + e + 0.0006, y, f"{v:.4f}", va="center", fontsize=8.6,
            color="#33415c")
ax.set_yticks(ys)
ax.set_yticklabels([t[0] for t in THRUST], fontsize=8.8)
ax.set_xlim(0.108, 0.131)
ax.set_ylim(-1.05, len(THRUST) - 0.3)
ax.set_xlabel(r"$\alpha_s(M_Z)$  (published values, same LEP thrust data)")
ax.set_title("Same data, six published maps", fontsize=11.5,
             fontweight="bold", color="#1f2a44", pad=8)
ax.annotate("shaded band: 9.3% envelope —\nidentical data, method choices only",
            xy=(0.1150, 0.0), xytext=(0.1085, -0.62),
            fontsize=9.0, fontweight="bold", color="#8a6400",
            ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color="#8a6400", lw=1.0))
ax.grid(axis="x", ls=":", alpha=0.4)
ax.set_axisbelow(True)

# --- right: mismatch index bars -------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
ledgers = [
    ("A  thrust, same data",   9.25, 0.00, None, "method-induced (same data)"),
    ("B  tau CIPT/FOPT, same data", 1.27, 0.00, None, "organization (same data)"),
    ("C  thrust vs lattice",   4.32, 0.72, 3.6, "open methodological issue"),
    ("D  EW fit vs world avg", 1.95, 0.00, 0.8, "within quoted errors"),
]
ys2 = np.arange(len(ledgers))[::-1]
for y, (name, dapp, M, z, note) in zip(ys2, ledgers):
    doc = dapp * (1 - M)
    res = dapp * M
    ax2.barh(y, doc, height=0.52, color="#7fa8d9", edgecolor="#4f74b5",
             lw=0.8, zorder=3)
    if res > 1e-9:
        ax2.barh(y, res, left=doc, height=0.52, color="#e2704a",
                 edgecolor="#b34a26", lw=0.8, zorder=3)
    tag = f"z={z:.1f}, " if z is not None else ""
    ax2.text(dapp + 0.18, y, f"{dapp:.1f}%   {tag}M={M:.2f}", va="center",
             fontsize=8.8, color="#33415c")
    ax2.text(0.12, y - 0.40, note, va="center", fontsize=7.8,
             color="#6b7686", style="italic")
ax2.set_yticks(ys2)
ax2.set_yticklabels([l[0] for l in ledgers], fontsize=8.8)
ax2.set_xlim(0, 16.5)
ax2.set_ylim(-0.9, len(ledgers) - 0.2)
ax2.set_xlabel(r"apparent gap $\Delta_{\rm app}$ (% of lower value)")
ax2.set_title("Mismatch index: what survives alignment", fontsize=11.5,
              fontweight="bold", color="#1f2a44", pad=8)
ax2.grid(axis="x", ls=":", alpha=0.4)
ax2.set_axisbelow(True)
from matplotlib.patches import Patch
ax2.legend(handles=[Patch(fc="#7fa8d9", ec="#4f74b5",
                          label="documented (errors / method)"),
                    Patch(fc="#e2704a", ec="#b34a26",
                          label="unexplained residual (M)")],
           loc="lower right", fontsize=8, framealpha=0.9)

fig.savefig(OUT / "fig7_alignment.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig7_alignment.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved figures/fig7_alignment.pdf")

# ---------------------------------------------------------------------------
# Figure 8: decision tree
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.6, 6.4), facecolor="white")
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
ax.set_title("The audit decision tree: two numbers enter, a budget leaves",
             fontsize=13.5, fontweight="bold", color="#1f2a44", pad=14)


def box(x, y, w, h, text, fc, ec, fs=9.0, bold=False):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                       boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=fc, ec=ec, lw=1.4)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color="#22304a", fontweight="bold" if bold else "normal",
            linespacing=1.4)
    return (x, y, w, h)


def diamond(x, y, w, h, text, fc="#fbf0cf", ec="#a87c0a"):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.8,
            color="#22304a", linespacing=1.35)
    return (x, y, w, h)


def arrow(p1, p2, label=None, lx=0, ly=0):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                        lw=1.5, color="#7d8a9c",
                        connectionstyle="arc3,rad=0")
    ax.add_patch(a)
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly
        ax.text(mx, my, label, fontsize=8.4, color="#4a5568",
                ha="center", va="center", fontweight="bold")


b1 = box(14, 54, 24, 7.5, "Two published numbers\n$a_A$, $a_B$", "#eef2f7", "#5b6b82", bold=True)
b2 = box(14, 42, 26, 8.5, "Write both nine-tuples\n$(\\kappa,S,N,\\mu,n_f,M,P,B,\\sigma)$", "#eef2f7", "#5b6b82")
d1 = diamond(14, 27.5, 24, 11, "Same frame?")
b3 = box(14, 10.5, 26, 9, "Compare directly;\nquote the four-part budget", "#e8f4ec", "#3c8a5b")
d2 = diamond(47, 27.5, 28, 12, "Convertible / matchable\nat fixed order?")
b4 = box(47, 10.5, 28, 9.5, "Convert or match (Table S2);\npropagate conversion order;\nthen compare + budget", "#e7eef9", "#4f74b5", fs=8.6)
b5 = box(82, 27.5, 28, 11, "No conversion available:\ncompare invariants only\n(residues, exponents, angles)", "#fbf0cf", "#a87c0a", fs=8.6)
b6 = box(82, 10.5, 28, 9.5, "Flag the remainder as open;\nnever pool it into an error bar", "#fdeedd", "#d17f26", fs=8.6)
b7 = box(82, 50, 28, 11, "Setup errors (wrong $n_f$,\nunconverted masses):\nfix the setup — do not propagate", "#fde8e8", "#b34a26", fs=8.6)

arrow((14, 50.2), (14, 46.3))
arrow((14, 37.7), (14, 33.1))
arrow((14, 22.0), (14, 15.1), "yes", lx=3.2)
arrow((26, 27.5), (33, 27.5), "no", ly=2.2)
arrow((47, 21.5), (47, 15.3), "yes", lx=3.4)
arrow((61, 27.5), (68, 27.5), "no", ly=2.2)
arrow((82, 22.0), (82, 15.3))
a = FancyArrowPatch((27, 44.5), (68, 49.5), arrowstyle="-|>",
                    mutation_scale=13, lw=1.3, color="#b34a26",
                    linestyle=(0, (4, 3)))
ax.add_patch(a)
ax.text(47, 49.6, "at any stage: detect a setup error", fontsize=8.2,
        color="#b34a26", style="italic", ha="center")

ax.text(50, 2.2,
        "Output: input / truncation / matching / setup decomposition "
        "+ mismatch index M (C30).",
        ha="center", fontsize=9.6, style="italic", color="#1f2a44")

fig.savefig(OUT / "fig8_decision_tree.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig8_decision_tree.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved figures/fig8_decision_tree.pdf")

# ---------------------------------------------------------------------------
# Figure 9: residual anatomy
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(12.4, 5.2), facecolor="white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0],
                      left=0.245, right=0.97, top=0.82, bottom=0.14,
                      wspace=0.30)
fig.suptitle("Anatomy of the open residuals", fontsize=15,
             fontweight="bold", y=0.965, color="#1f2a44")

# --- left: scale of the open residual vs published method scales ----------
ax = fig.add_subplot(gs[0, 0])
rows = [
    ("same-data thrust envelope (A)",        0.0, 9.25, "#3c8a5b", "bar"),
    ("leading power-correction inclusion",   6.0, 12.0, "#dd8a2b", "band"),
    ("one perturbative order (local)",       3.76, 4.74, "#7d8a9c", "band"),
    ("same-data NLL+MC $\\to$ N$^3$LL+R-gap", 0.0, 3.26, "#4f74b5", "bar"),
    ("open thrust$-$lattice residual (C)",   0.0, 3.12, "#e2704a", "bar"),
    ("genuine 1$\\to$2-loop shape shift (C1)", 0.0, 1.147, "#7a57b0", "bar"),
]
ys = np.arange(len(rows))[::-1]
for y, (label, lo, hi, c, kind) in zip(ys, rows):
    if kind == "band":
        ax.barh(y, hi - lo, left=lo, height=0.5, color=c, alpha=0.45,
                edgecolor=c, lw=1.2, zorder=3)
        ax.plot([(lo + hi) / 2], [y], marker="|", ms=14, color=c, zorder=4)
        ax.text(hi + 0.25, y, f"{lo:.1f}$-${hi:.1f}%", va="center",
                fontsize=8.6, color="#33415c")
    else:
        ax.barh(y, hi, height=0.5, color=c, edgecolor=c, lw=0.8,
                alpha=0.9, zorder=3)
        ax.text(hi + 0.25, y, f"{hi:.2f}%", va="center", fontsize=8.6,
                color="#33415c")
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
ax.set_xlim(0, 14.5)
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xlabel("size relative to $\\alpha_s(M_Z)$ (%)")
ax.set_title("The open residual is methodological in scale",
             fontsize=11.5, fontweight="bold", color="#1f2a44", pad=8)
ax.grid(axis="x", ls=":", alpha=0.4)
ax.set_axisbelow(True)
ax.annotate("3.1%: below one order,\nabout 1/3 of the power-correction shift",
            xy=(2.9, 1.0), xytext=(5.6, 0.15),
            fontsize=8.8, fontweight="bold", color="#b34a26",
            ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#b34a26", lw=1.1))

# --- right: formal CDF II decomposition (ledger E) -------------------------
ax2 = fig.add_subplot(gs[0, 1])
gap, doc_sm, unexp, cdf_sig = 78.1, 5.4, 72.7, 9.4
ax2.barh(1, doc_sm, height=0.55, color="#7fa8d9", edgecolor="#4f74b5",
         lw=0.9, zorder=3, label="documented SM (inputs+trunc, quadr.)")
ax2.barh(1, unexp, left=doc_sm, height=0.55, color="#e2704a",
         edgecolor="#b34a26", lw=0.9, zorder=3,
         label="unexplained by published inputs/truncation")
ax2.errorbar(gap, 1, xerr=cdf_sig, fmt="none", ecolor="#22304a",
             capsize=5, lw=1.6, zorder=4)
ax2.text(gap + cdf_sig + 1.5, 1, "78.1 MeV", va="center", fontsize=9.2,
         fontweight="bold", color="#22304a")
ax2.text(doc_sm / 2, 1.62, "5.4", ha="center", fontsize=8.6, color="#2b4a75")
ax2.text(doc_sm + unexp / 2, 1.62, "$\\geq$72.7 MeV", ha="center",
         fontsize=9.0, fontweight="bold", color="#8c3418")
ax2.text(0, 0.02,
         "$E_{\\rm doc}$ = quadrature(3.7 inputs, 4 trunc., 9.4 CDF exp) "
         "= 10.9 MeV\n"
         "pull $z=78.1/10.9=7.2$, $M=0.86$;  with the published Gfitter "
         "total theory width\n"
         "7.0 MeV (correlations/indirect fit): $E_{\\rm doc}=11.7$ MeV, "
         "$z=6.7$, $M=0.85$",
         fontsize=8.6, color="#33415c", va="center", linespacing=1.6)
ax2.set_xlim(0, 105)
ax2.set_ylim(-0.75, 2.3)
ax2.set_yticks([1])
ax2.set_yticklabels(["CDF II $-$ SM"], fontsize=9.2)
ax2.set_xlabel("MeV")
ax2.set_title("CDF II: a 6.7$-$7.2$\\sigma$ residual after documented theory alignment",
             fontsize=10.8, fontweight="bold", color="#1f2a44", pad=8)
ax2.grid(axis="x", ls=":", alpha=0.4)
ax2.set_axisbelow(True)
ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.9)

fig.savefig(OUT / "fig9_residual_anatomy.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig9_residual_anatomy.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved figures/fig9_residual_anatomy.pdf")

# ---------------------------------------------------------------------------
# Figure 10: anatomy of the mismatch index definition
#   (a) apparent gap -> documented (removed) -> residual fraction M
#   (b) how the nine layers enter E_doc
#   (c) the bounded map M(z) = max(0, 1 - 1/z) with the paper's ledgers
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.6, 6.3), facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.30, 1.00], height_ratios=[1.42, 1.0],
                      left=0.105, right=0.985, top=0.90, bottom=0.075,
                      wspace=0.30, hspace=0.42)
fig.suptitle("The mismatch index: from an apparent gap to a bounded pull",
             fontsize=11.5, fontweight="bold", y=0.972, color="#1f2a44")

# --- (a) stacked decomposition --------------------------------------------
axA = fig.add_subplot(gs[0, 0])
rows = [
    ("A  thrust, same data", 0.00, "z undefined: method", "M = 0"),
    ("C  thrust vs lattice", 0.722, "z = 3.6", "M = 0.72"),
    ("E  CDF II (direct)", 0.861, "z = 7.2", "M = 0.86"),
    ("E  CDF II (Gfitter)", 0.850, "z = 6.7", "M = 0.85"),
]
ya = np.arange(len(rows))[::-1]
for y, (name, M, tag, lab) in zip(ya, rows):
    doc = 100.0 * (1.0 - M)
    res = 100.0 * M
    axA.barh(y, doc, height=0.56, color="#7fa8d9", edgecolor="#4f74b5",
             lw=0.7, zorder=3)
    if res > 1e-9:
        axA.barh(y, res, left=doc, height=0.56, color="#e2704a",
                 edgecolor="#b34a26", lw=0.7, zorder=3)
    axA.text(103.0, y + 0.12, lab, va="center", fontsize=8.0,
             color="#8c3418" if M > 0 else "#2b4a75", fontweight="bold")
    axA.text(103.0, y - 0.22, tag, va="center", fontsize=7.4,
             color="#6b7686")
axA.set_yticks(ya)
axA.set_yticklabels([r[0] for r in rows], fontsize=8.0)
axA.set_xlim(0, 142)
axA.axvline(100, color="#33415c", lw=0.7, ls="--", alpha=0.6)
axA.set_xticks([0, 25, 50, 75, 100])
axA.tick_params(axis="x", labelsize=7.8)
axA.set_xlabel("share of the apparent gap $\\Delta_{\\rm app}$ (%)", fontsize=8.2)
axA.set_title("(a) gap = documented + residual", fontsize=9.6,
              fontweight="bold", color="#1f2a44", pad=6)
axA.grid(axis="x", ls=":", alpha=0.4)
axA.set_axisbelow(True)
from matplotlib.patches import Patch
axA.set_xlabel("share of the apparent gap $\\Delta_{\\rm app}$ (%)\n"
               "blue: documented (removed by alignment);  red: residual fraction $M$",
               fontsize=8.0, labelpad=4)

# --- (c) bounded map M(z) ---------------------------------------------------
axC = fig.add_subplot(gs[0, 1])
zz = np.linspace(0.001, 12, 600)
mm = np.maximum(0.0, 1.0 - 1.0 / zz)
axC.plot(zz, mm, color="#1f2a44", lw=1.9, zorder=3)
axC.axhline(1.0, color="#8c3418", lw=0.9, ls=":", alpha=0.8)
axC.text(11.8, 0.945, "asymptote M = 1", ha="right", fontsize=7.2,
         color="#8c3418")
axC.axvline(1.0, color="#6b7686", lw=0.8, ls="--", alpha=0.7)
axC.text(1.3, 0.03, "z = 1", fontsize=7.0, color="#6b7686")
pts = [(0.78, 0.0, "D: M=0", "#6b7686", (1.5, 0.13)),
       (3.60, 0.722, "C: M=0.72", "#3c8a5b", (1.4, -0.20)),
       (6.66, 0.850, "E: 0.85", "#c98a1a", (-2.5, -0.24)),
       (7.19, 0.861, "E: 0.86", "#d1572e", (-1.5, 0.15))]
for x, y, lab, col, (dx, dy) in pts:
    axC.plot([x], [y], "o", color=col, ms=5.2, zorder=5)
    axC.annotate(lab, xy=(x, y), xytext=(x + dx, y + dy), fontsize=7.2,
                 color=col, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
axC.set_xlim(0, 12)
axC.set_ylim(0, 1.08)
axC.tick_params(labelsize=7.8)
axC.set_xlabel("pull $z = \\Delta_{\\rm app}/E_{\\rm doc}$", fontsize=8.2)
axC.set_ylabel("mismatch index $M$", fontsize=8.2)
axC.set_title("(c) bounded map $M=\\max(0,1-1/z)$", fontsize=9.6,
              fontweight="bold", color="#1f2a44", pad=6)
axC.grid(ls=":", alpha=0.4)
axC.set_axisbelow(True)

# --- (b) nine layers -> entry into E_doc (bottom, full width) --------------
axB = fig.add_subplot(gs[1, :])
axB.set_xlim(0, 3)
axB.set_ylim(0, 3.38)
axB.axis("off")
layers = [
    ("F1", "normalization", "zero (converted)", "#2f8f83"),
    ("F2", "scheme", "zero (converted)", "#2f8f83"),
    ("F3", "mass definition", "zero (converted)", "#2f8f83"),
    ("F4", "mixing angle", "zero (converted)", "#2f8f83"),
    ("F5", "flavor threshold", "matching truncation", "#c98a1a"),
    ("F6", "truncation order", "missing-order term", "#d1572e"),
    ("F7", "EW input scheme", "zero; data $1\\sigma$", "#2f8f83"),
    ("F8", "basis", "zero (converted)", "#2f8f83"),
    ("F9", "continuation sheet", "zero (fixed)", "#6b7686"),
]
for i, (fid, nm, entry, col) in enumerate(layers):
    col_i, row_i = i % 3, i // 3
    x0 = col_i + 0.03
    y0 = 1.98 - row_i * 0.78
    axB.add_patch(FancyBboxPatch((x0, y0), 0.94, 0.68,
                                 boxstyle="round,pad=0.012,rounding_size=0.07",
                                 fc=col, ec="none", alpha=0.12, zorder=1))
    axB.add_patch(FancyBboxPatch((x0, y0), 0.94, 0.68,
                                 boxstyle="round,pad=0.012,rounding_size=0.07",
                                 fc="none", ec=col, lw=1.2, zorder=2))
    axB.text(x0 + 0.055, y0 + 0.50, fid, fontsize=9.2, fontweight="bold",
             color=col, va="center")
    axB.text(x0 + 0.30, y0 + 0.50, nm, fontsize=7.4, color="#26324a",
             va="center", ha="left")
    axB.text(x0 + 0.055, y0 + 0.17, "in $E_{\\rm doc}$: " + entry,
             fontsize=7.4, color="#33415c", va="center")
axB.text(0.03, 3.26, "(b) how each of the nine layers enters $E_{\\rm doc}$",
         fontsize=9.6, fontweight="bold", color="#1f2a44")
axB.text(0.03, -0.30,
         "Convertible layers are removed exactly at a stated order, so their contribution is zero; the conversion truncation is booked under F6.\n"
         "Setup errors (wrong $n_f$, unconverted mass) are excluded, fixed rather than propagated. No layer carries a fitted weight.",
         fontsize=7.1, color="#4a5568", linespacing=1.55)

fig.savefig(OUT / "fig10_mismatch_definition.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig10_mismatch_definition.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved figures/fig10_mismatch_definition.pdf")
