#!/usr/bin/env python3
"""Generate the clean, journal-style obstruction map for the PLB Letter.

Outputs
-------
figures/fig1_PLB_obstruction_map.pdf
figures/fig1_PLB_obstruction_map.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# branch label, short result, number of leaves, status
BRANCHES = [
    ("Fixed points &\nanomalies", "3 families; localized anomalies cancel", 4, "consistent"),
    ("75 vacuum &\nDTS", "exact F/D-flat runaway; tuned vacuum", 6, "no-go"),
    ("R symmetry,\nmu & dim-5", "re-breaking restores mu and dim-5", 6, "tension"),
    ("Brane 126 &\nU(1)_5", "tuned soft zero mode; fragile", 7, "tension"),
    ("Discrete\nsymmetries", "four doublets or mu + dim-5", 5, "no-go"),
    ("Flavor /\nZ12 texture", "tuned existence fits only", 5, "tension"),
    ("Gauge\nunification", "free brane kinetic / thresholds", 6, "tension"),
    ("Proton\ndecay", "chirality-sensitive; not sharp", 5, "tension"),
    ("Moduli &\ncosmology", "unstabilized; existence-level", 5, "no-go"),
]

COLORS = {
    "consistent": "#0072B2",
    "tension": "#D55E00",
    "no-go": "#B2182B",
}
LIGHT = {
    "consistent": "#E6F2F8",
    "tension": "#FBEEE2",
    "no-go": "#F8E7E9",
}
TAG = {
    "consistent": "consistent",
    "tension": "tension / tuned",
    "no-go": "obstruction",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(7.2, 5.9))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# Root box
root_x, root_y = 0.018, 0.50
root_w, root_h = 0.145, 0.24
ax.add_patch(FancyBboxPatch((root_x, root_y - root_h / 2), root_w, root_h,
                            boxstyle="round,pad=0.006,rounding_size=0.010",
                            fc="#F3F4F6", ec="#555555", lw=0.8))
ax.text(root_x + root_w / 2, root_y + 0.035,
        r"$T^2/Z_3$ SO(10)", ha="center", va="center", fontsize=9.2,
        fontweight="bold", color="#111111")
ax.text(root_x + root_w / 2, root_y - 0.005,
        "anomaly-free skeleton", ha="center", va="center", fontsize=7.1,
        color="#222222")
ax.text(root_x + root_w / 2, root_y - 0.055,
        "49 leaves / 9 branches", ha="center", va="center", fontsize=6.8,
        color="#444444")

x_branch = 0.235
box_w = 0.745
top_y = 0.925
bottom_y = 0.075
ys = [top_y - i * (top_y - bottom_y) / (len(BRANCHES) - 1) for i in range(len(BRANCHES))]

# Connector bus
bus_x = 0.192
ax.plot([root_x + root_w, bus_x], [root_y, root_y], color="#888888", lw=0.7, zorder=1)
ax.plot([bus_x, bus_x], [ys[-1], ys[0]], color="#888888", lw=0.7, zorder=1)
for y in ys:
    ax.plot([bus_x, x_branch - 0.006], [y, y], color="#888888", lw=0.7, zorder=1)
    ax.add_patch(Circle((bus_x, y), 0.0025, fc="#888888", ec="none", zorder=3))

for y, (name, result, nleaf, status) in zip(ys, BRANCHES):
    col = COLORS[status]
    # Branch box
    h = 0.066
    ax.add_patch(FancyBboxPatch((x_branch, y - h / 2), box_w, h,
                                boxstyle="round,pad=0.004,rounding_size=0.007",
                                fc=LIGHT[status], ec=col, lw=0.75, zorder=2))
    # Left color stripe
    ax.add_patch(FancyBboxPatch((x_branch, y - h / 2), 0.008, h,
                                boxstyle="square,pad=0", fc=col, ec="none", zorder=3))
    ax.text(x_branch + 0.020, y + 0.006, name, ha="left", va="center",
            fontsize=8.0, fontweight="bold", color="#111111", linespacing=0.95)
    ax.text(x_branch + 0.148, y + 0.001, result, ha="left", va="center",
            fontsize=7.45, color="#222222")
    # Leaf dots inside branch box near right edge
    dot_x0 = 0.895
    dx = 0.0135
    for k in range(nleaf):
        ax.add_patch(Circle((dot_x0 + k * dx, y), 0.0051, fc=col,
                            ec="white", lw=0.35, zorder=4))
    ax.text(x_branch + box_w - 0.012, y - 0.021, f"{nleaf} leaves",
            ha="right", va="center", fontsize=6.4, color=col)

# Legend (top)
legend_items = [
    ("consistent", "consistent"),
    ("tension", "tension / tuned"),
    ("no-go", "explicit obstruction"),
]
handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[k],
                  markeredgecolor="white", markersize=7, label=lab)
           for k, lab in legend_items]
leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 1.005),
                ncol=3, frameon=False, fontsize=7.4, handletextpad=0.35,
                columnspacing=1.4, borderaxespad=0.0)
for txt in leg.get_texts():
    txt.set_color("#222222")

# Footnote
ax.text(0.018, 0.012,
        "Leaf count = nodes in the 49-leaf atlas; status is the physics outcome, "
        "not the execution status of an assertion.",
        ha="left", va="bottom", fontsize=6.5, color="#444444", style="italic")

fig.subplots_adjust(left=0.005, right=0.995, top=0.955, bottom=0.025)
fig.savefig(FIG / "fig1_PLB_obstruction_map.pdf", bbox_inches="tight")
fig.savefig(FIG / "fig1_PLB_obstruction_map.png", dpi=400, bbox_inches="tight")
plt.close(fig)
print("wrote", FIG / "fig1_PLB_obstruction_map.pdf")
print("wrote", FIG / "fig1_PLB_obstruction_map.png")