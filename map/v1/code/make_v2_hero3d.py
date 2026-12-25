#!/usr/bin/env python3
"""
make_v2_hero3d.py -- 3D "error cone" summary figure for the v2 manuscript.
Every point lies on the cone sigma_tot = sqrt(sigma_q^2 + sigma_f^2); the red
ring marks the 0.1% target. Reads outputs/frame_average_results.json.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
R = json.load(open(os.path.join(ROOT, "outputs", "frame_average_results.json")))

a, nl = R["aligned_all"], R["aligned_nonlattice"]
fa, fnl = R["floor_all"], R["floor_nonlattice"]
ws = R["pdg"]["world"][1] / 0.1180 * 100
wnl = R["pdg"]["nonlattice"][1] / 0.1175 * 100

pts = [
    ("PDG 2024 world  (0.76%, total)", ws, 0.0, "0.55"),
    ("PDG non-lattice  (0.85%, total)", wnl, 0.0, "0.30"),
    ("frame-aligned, all 36  (0.50%)", a["quoted"] / a["est"] * 100, a["frame"] / a["est"] * 100, "#2166ac"),
    ("frame-aligned, non-lattice  (0.67%)", nl["quoted"] / nl["est"] * 100, nl["frame"] / nl["est"] * 100, "#d95f02"),
    ("convention floor, all  (0.31%)", 0.0, fa["tot"] / fa["est"] * 100, "#7fb3e0"),
    ("convention floor, non-lattice  (0.55%)", 0.0, fnl["tot"] / fnl["est"] * 100, "#f2b56b"),
]

fig = plt.figure(figsize=(7.0, 5.4))
ax = fig.add_subplot(111, projection="3d")
X, Y = np.meshgrid(np.linspace(0, 0.9, 70), np.linspace(0, 0.9, 70))
Z = np.sqrt(X ** 2 + Y ** 2)
ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.36, linewidth=0, antialiased=True, vmin=0, vmax=1.0,
                rcount=70, ccount=70)
ax.contour(X, Y, Z, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="0.5", linewidths=0.5, offset=0)
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(0.1 * np.cos(th), 0.1 * np.sin(th), 0.1 + 0 * th, color="#c0392b", lw=2.4)
ax.text(0.14, 0.02, 0.13, "0.1% target", color="#c0392b", fontsize=8.4)

handles = []
for lab, x, y, c in pts:
    z = np.hypot(x, y)
    ax.scatter([x], [y], [z], s=64, color=c, edgecolor="k", lw=0.7, depthshade=False, zorder=10)
    ax.plot([x, x], [y, y], [0, z], ls=":", color="0.45", lw=0.9)
    handles.append(Line2D([], [], marker="o", ls="none", markerfacecolor=c, markeredgecolor="k",
                          markersize=7, label=lab))
handles.append(Line2D([], [], color="#c0392b", lw=2.2, label="0.1% target ring"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, -0.02), ncol=2,
          fontsize=7.2, frameon=False, handletextpad=0.4, columnspacing=1.2)

ax.set_xlabel(r"quoted component [%]", labelpad=4, fontsize=8.2)
ax.set_ylabel(r"frame component [%]", labelpad=4, fontsize=8.2)
ax.set_zlabel(r"total $\sigma(\alpha_s)$ [%]", labelpad=5, fontsize=8.2)
ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9); ax.set_zlim(0, 0.95)
ax.view_init(elev=30, azim=-60)
ax.tick_params(labelsize=7)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor((1, 1, 1, 0.0)); axis.pane.set_edgecolor("0.85")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_v2_cone3d.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig_v2_cone3d.png"), bbox_inches="tight")
print("wrote fig_v2_cone3d")
