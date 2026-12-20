#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_hero_figure.py — summary / hero figure for the audit paper.

"One terrain, many maps; one invariant spine."

Top row: the SAME schematic coupling manifold and RG trajectory drawn under
three different frame maps (normalization/scheme; scale/flavor threshold;
continuation sheet).  The terrain and the gold trajectory are conceptual
(schematic), not data.  Fixed-point beacons survive every map.

Bottom row: the five-step audit protocol.

Outputs: figures/fig6_audit_atlas.{pdf,png}
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# schematic terrain and physical RG trajectory (shared before any map)
# ---------------------------------------------------------------------------
g = np.linspace(-3.0, 3.0, 46)
X0, Y0 = np.meshgrid(g, g)


def terrain(x, y):
    return (0.16 * np.sin(1.15 * x) * np.cos(1.05 * y)
            + 0.05 * np.cos(0.7 * (x + y)) - 0.10)


Z0 = terrain(X0, Y0)

t = np.linspace(0, 1, 240)
r = 2.55 * (1 - t) ** 1.25 + 0.55
ang = 0.4 + 2.6 * np.pi * t
xt = r * np.cos(ang)
yt = r * np.sin(ang)
zt = terrain(xt, yt) + 0.05

# a second fixed point / beacon
fx, fy = -1.7, -1.5
fz = terrain(fx, fy) + 0.05


def map_scheme(x, y, z):
    """F1 normalization + F2 scheme-like nonlinear reparametrization."""
    return (1.12 * x + 0.28 * np.sin(0.9 * y),
            0.88 * y + 0.28 * np.sin(0.9 * x),
            z)


def map_threshold(x, y, z):
    """F5 scale/flavor threshold: radial kink at the matching radius."""
    rr = np.hypot(x, y)
    th = np.arctan2(y, x)
    kink = 0.30 * np.maximum(rr - 1.25, 0.0)
    r2 = rr + kink
    return r2 * np.cos(th), r2 * np.sin(th), z


def map_sheet(x, y, z):
    """F9 analytic-continuation sheet: smooth fold/shear."""
    return (x + 0.12 * np.sin(0.8 * y),
            y + 0.55 * np.sin(0.85 * x),
            z + 0.10 * np.sin(0.9 * x) * np.cos(0.8 * y))


MAPS = [
    (map_scheme, "#4f74b5", "Map 1 · normalization & scheme",
     r"$\kappa,\;S$  (F1–F2)"),
    (map_threshold, "#dd8a2b", "Map 2 · scale & flavor threshold",
     r"$\mu,\;n_f$  (F5)"),
    (map_sheet, "#7a57b0", "Map 3 · continuation sheet",
     r"$\sigma$  (F9)"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
})

fig = plt.figure(figsize=(12.2, 8.6), facecolor="white")
gs = fig.add_gridspec(2, 3, height_ratios=[2.55, 1.0],
                      left=0.02, right=0.98, top=0.90, bottom=0.03,
                      hspace=0.02, wspace=0.02)

fig.suptitle("One theory, many maps — and the invariant thread between them",
             fontsize=15.5, fontweight="bold", y=0.965, color="#1f2a44")

for k, (mp, color, title, layers) in enumerate(MAPS):
    ax = fig.add_subplot(gs[0, k], projection="3d")
    X, Y, Z = mp(X0, Y0, Z0)
    ax.plot_surface(X, Y, Z, color="#e9f1f8", alpha=0.72,
                    linewidth=0, antialiased=True, shade=True)
    # sparse colored coordinate grid
    step = 4
    for i in range(0, X.shape[0], step):
        ax.plot(X[i, :], Y[i, :], Z[i, :] + 0.004,
                color=color, lw=0.55, alpha=0.55)
    for j in range(0, X.shape[1], step):
        ax.plot(X[:, j], Y[:, j], Z[:, j] + 0.004,
                color=color, lw=0.55, alpha=0.55)

    xt2, yt2, zt2 = mp(xt, yt, zt)
    ax.plot(xt2, yt2, zt2 + 0.02, color="white", lw=4.2,
            solid_capstyle="round", alpha=0.9, zorder=5)
    ax.plot(xt2, yt2, zt2 + 0.02, color="#d4a017", lw=2.3,
            solid_capstyle="round", zorder=6)

    fx2, fy2, fz2 = mp(np.array([fx]), np.array([fy]), np.array([fz]))
    ax.scatter(xt2[-1:], yt2[-1:], zt2[-1:] + 0.03, marker="*",
               s=260, color="#e8b923", edgecolor="#8a6400",
               linewidth=0.8, zorder=10)
    ax.scatter(fx2, fy2, fz2 + 0.03, marker="*", s=150,
               color="#e8b923", edgecolor="#8a6400",
               linewidth=0.7, zorder=10)

    ax.view_init(elev=27, azim=-58)
    ax.set_box_aspect((1, 1, 0.42))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#cfd8e3")
    ax.grid(False)
    ax.set_title(title, fontsize=11, fontweight="bold",
                 color=color, pad=2)
    ax.text2D(0.5, 0.02, layers, transform=ax.transAxes,
              ha="center", va="bottom", fontsize=9.5, color="#33415c")

ax0 = fig.axes[0]
ax0.text2D(0.02, 0.97, "gold thread: RG trajectory\nstars: fixed-point data\n(invariant under remapping)",
           transform=ax0.transAxes, ha="left", va="top",
           fontsize=8.2, color="#7a5a08", linespacing=1.4,
           bbox=dict(boxstyle="round,pad=0.35", fc="white",
                     ec="#e3cf8a", alpha=0.85))

# ---------------------------------------------------------------------------
# bottom: five-step audit pipeline
# ---------------------------------------------------------------------------
axb = fig.add_subplot(gs[1, :])
axb.set_xlim(0, 100); axb.set_ylim(0, 36); axb.axis("off")

boxes = [
    ("1  Label the frame",
     "nine-tuple\n$(\\kappa,S,N,\\mu,n_f,M,P,B,\\sigma)$",
     "#eef2f7", "#5b6b82"),
    ("2  Convert / match",
     "fixed-order conversion;\nthreshold matching",
     "#e7eef9", "#4f74b5"),
    ("3  Extract invariants",
     "residues, critical exponents,\nsimilarity data",
     "#fbf0cf", "#a87c0a"),
    ("4  Separate the budget",
     "inputs, truncation,\nmatching and setup errors",
     "#fdeedd", "#d17f26"),
    ("5  Compare in one frame",
     "same conventions:\npredictions are falsifiable",
     "#e8f4ec", "#3c8a5b"),
]

w, h, y0 = 17.2, 17.5, 11.5
xs = np.linspace(1.6, 100 - 1.6 - w, 5)
for i, (x, (head, body, fc, ec)) in enumerate(zip(xs, boxes)):
    box = FancyBboxPatch((x, y0), w, h,
                         boxstyle="round,pad=0.35,rounding_size=1.4",
                         linewidth=1.4, edgecolor=ec, facecolor=fc,
                         mutation_aspect=1.0)
    axb.add_patch(box)
    axb.text(x + w / 2, y0 + h - 3.4, head, ha="center", va="top",
             fontsize=9.8, fontweight="bold", color=ec)
    axb.text(x + w / 2, y0 + h - 7.6, body, ha="center", va="top",
             fontsize=8.3, color="#2b3445", linespacing=1.5)
    if i < 4:
        ar = FancyArrowPatch((x + w + 0.25, y0 + h / 2),
                             (xs[i + 1] - 0.25, y0 + h / 2),
                             arrowstyle="-|>", mutation_scale=14,
                             lw=1.6, color="#8a97a8")
        axb.add_patch(ar)

axb.text(50, 4.0,
         "Align the maps before comparing the numbers — "
         "only convention-independent data survive every frame.",
         ha="center", va="center", fontsize=10.5, style="italic",
         color="#1f2a44")

fig.savefig(OUT / "fig6_audit_atlas.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig6_audit_atlas.png", dpi=300, bbox_inches="tight")
print("saved figures/fig6_audit_atlas.pdf")
