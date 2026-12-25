#!/usr/bin/env python3
"""
make_v2_figures.py -- figures for the v2 manuscript
  fig_v2_forest.{pdf,png} : 36 PDG 2024 alpha_s determinations, category half-range
                            bands, PDG world average and frame-aligned band
  fig_v2_floor.{pdf,png}  : error decomposition and distance to the 0.1% target
  fig_v2_census.{pdf,png} : error-coverage scatter and frame-reporting census
Reads outputs/frame_average_results.json and outputs/frame_census_results.json.
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.4,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "savefig.bbox": "tight", "savefig.dpi": 220,
})

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
CAT_LABEL = {"tau": r"$\tau$ decays & low $Q^2$", "QQbar": r"$Q\bar{Q}$ bound states",
             "PDF": "PDF fits", "jets": r"$e^+e^-$ jets & shapes", "hadron": "hadron colliders",
             "EW": "electroweak", "lattice": "lattice (FLAG)"}
COL = {"tau": "#1f77b4", "QQbar": "#ff7f0e", "PDF": "#2ca02c", "jets": "#d62728",
       "hadron": "#9467bd", "EW": "#8c564b", "lattice": "#17becf"}

rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv"))))
for r in rows:
    r["value"] = float(r["value"]); r["err"] = float(r["err"])
AV = json.load(open(os.path.join(ROOT, "outputs", "frame_average_results.json")))
CE = json.load(open(os.path.join(ROOT, "outputs", "frame_census_results.json")))


# ----------------------------------------------------------------------------
def fig_forest():
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.axvspan(AV["pdg"]["world"][0] - AV["pdg"]["world"][1],
               AV["pdg"]["world"][0] + AV["pdg"]["world"][1],
               color="0.75", alpha=0.35, lw=0, zorder=0)
    ax.axvline(AV["pdg"]["world"][0], color="0.35", ls="--", lw=0.9, zorder=1)
    a = AV["aligned_all"]
    ax.axvspan(a["est"] - a["tot"], a["est"] + a["tot"], color="#3b6fb6", alpha=0.16, lw=0, zorder=0)
    ax.axvline(a["est"], color="#1f3f7a", lw=1.2, zorder=1)

    y = 0.0
    yticks, ylabels = [], []
    for c in CATS:
        rs = [r for r in rows if r["category"] == c]
        sc = AV["spreads_half_range"][c]
        m = np.mean([r["value"] for r in rs])
        ax.axhspan(y - 0.5, y + len(rs) - 0.5, xmin=0, xmax=1, color=COL[c], alpha=0.05, lw=0, zorder=0)
        ax.fill_betweenx([y - 0.42, y + len(rs) - 0.58], m - sc, m + sc,
                         color=COL[c], alpha=0.20, lw=0, zorder=1)
        ys = []
        for r in rs:
            ax.errorbar(r["value"], y, xerr=r["err"], fmt="o", ms=3.6, color=COL[c],
                        ecolor=COL[c], elinewidth=1.1, capsize=1.8, capthick=0.9, zorder=4)
            ys.append(y)
            y += 1.0
        yc = np.mean(ys)
        ax.plot([m], [yc], marker="D", ms=6.2, mfc="white", mec=COL[c], mew=1.3, zorder=5)
        ax.errorbar([m], [yc], xerr=[np.mean([r["err"] for r in rs])], fmt="none",
                    ecolor=COL[c], elinewidth=1.6, capsize=3, capthick=1.2, zorder=5)
        yticks.append(yc)
        ylabels.append(f"{CAT_LABEL[c]}\n(n={len(rs)}, spread {sc/0.118*100:.1f}%)")
        y += 0.9

    ax.set_yticks(yticks); ax.set_yticklabels(ylabels)
    ax.set_xlim(0.1102, 0.1270)
    ax.set_ylim(y - 0.3, -0.7)
    ax.set_xlabel(r"$\alpha_s(M_Z)$")
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [
        Line2D([], [], marker="o", ls="none", color="0.3", ms=3.6, label="determination (quoted total error)"),
        Line2D([], [], marker="D", ls="none", mfc="white", mec="0.3", ms=5.5, label="category pre-average (unweighted)"),
        Patch(fc="0.7", alpha=0.4, label="PDG 2024 world average ($\\pm0.0009$)"),
        Patch(fc="#3b6fb6", alpha=0.35, label="frame-aligned, 36 entries ($\\pm0.0006$)"),
        Patch(fc="0.5", alpha=0.3, label="category half-range $s_c$"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.105),
              ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.0)
    fig.savefig(os.path.join(FIG, "fig_v2_forest.pdf"))
    fig.savefig(os.path.join(FIG, "fig_v2_forest.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
def fig_floor():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.35, 1]})
    a, nl = AV["aligned_all"], AV["aligned_nonlattice"]
    fa, fnl = AV["floor_all"], AV["floor_nonlattice"]
    items = [
        ("PDG world\n(2024)", AV["pdg"]["world"][1], None),
        ("frame-aligned\nall 36", a["tot"], (a["quoted"], a["frame"])),
        ("PDG non-lattice\n(Eq. 9.24)", AV["pdg"]["nonlattice"][1], None),
        ("frame-aligned\nnon-lattice 35", nl["tot"], (nl["quoted"], nl["frame"])),
    ]
    yy = np.arange(len(items))[::-1]
    for yi, (lab, tot, parts) in zip(yy, items):
        if parts is None:
            ax1.barh(yi, tot * 1e3, height=0.62, color="0.72", edgecolor="0.45", lw=0.6)
            ax1.text(tot * 1e3 + 0.015, yi, f"{tot*1e3:.2f}", va="center", fontsize=8.2, color="0.25")
        else:
            q, f = parts
            ax1.barh(yi, q * 1e3, height=0.62, color="#3b6fb6", edgecolor="#1f3f7a", lw=0.5)
            ax1.barh(yi, f * 1e3, left=q * 1e3, height=0.62, color="#e2a03f", edgecolor="#9c6a1a", lw=0.5)
            ax1.text(tot * 1e3 + 0.015, yi, f"{tot*1e3:.2f}", va="center", fontsize=8.2, color="0.25")
    ax1.axvline(0.118, color="#c0392b", ls=":", lw=1.1)
    ax1.text(0.118 + 0.010, 2.5, "0.1% target", color="#c0392b", fontsize=8.2)
    ax1.set_yticks(yy); ax1.set_yticklabels([i[0] for i in items])
    ax1.set_xlabel(r"uncertainty on $\alpha_s(M_Z)$  [$10^{-3}$]")
    ax1.set_xlim(0, 1.12)
    ax1.set_title("(a)  quoted (blue) + frame (gold) error budget", loc="left")
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # (b) relative uncertainty bar chart
    labels = ["PDG\nworld", "aligned\nall", "floor\nall", "aligned\nnon-lat.", "floor\nnon-lat."]
    vals = [AV["pdg"]["world"][1] / 0.1180 * 100, a["tot"] / a["est"] * 100,
            fa["tot"] / fa["est"] * 100, nl["tot"] / nl["est"] * 100, fnl["tot"] / fnl["est"] * 100]
    cols = ["0.72", "#3b6fb6", "#7fa8dc", "#e2a03f", "#f0c987"]
    xx = np.arange(len(labels))
    ax2.bar(xx, vals, color=cols, edgecolor="0.4", lw=0.6, width=0.68)
    for xi, v in zip(xx, vals):
        ax2.text(xi, v + 0.02, f"{v:.2f}%", ha="center", fontsize=8.2)
    ax2.axhline(0.1, color="#c0392b", ls=":", lw=1.1)
    ax2.legend(handles=[Line2D([], [], ls=":", color="#c0392b", lw=1.1, label="0.1% target")],
               loc="upper right", frameon=False)
    ax2.set_xticks(xx); ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0, 0.95)
    ax2.set_ylabel(r"relative uncertainty [%]")
    ax2.set_title("(b)  distance to 0.1%", loc="left")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_v2_floor.pdf"))
    fig.savefig(os.path.join(FIG, "fig_v2_floor.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
def fig_census():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    # (a) quoted error vs category half-range
    lim = (0.0006, 0.0062)
    ax1.plot(lim, lim, ls="--", color="0.4", lw=0.9)
    ax1.fill_between(lim, lim, lim[1], color="0.9", alpha=0.5, lw=0)
    nund = 0
    for c in ["tau", "QQbar", "PDF", "jets", "hadron", "EW"]:
        rs = [r for r in rows if r["category"] == c]
        s = AV["spreads_half_range"][c]
        xs = [s] * len(rs); ys = [r["err"] for r in rs]
        under = [y < s - 1e-12 for y in ys]
        nund += sum(under)
        ax1.scatter(xs, ys, s=26, color=COL[c], alpha=0.85, edgecolor="white", lw=0.4, label=CAT_LABEL[c], zorder=3)
        for x, yv, u in zip(xs, ys, under):
            if u:
                ax1.scatter([x], [yv], s=70, facecolors="none", edgecolors="#c0392b", lw=1.1, zorder=4)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.0009, 0.0029); ax1.set_ylim(0.0007, 0.0065)
    ax1.set_xlabel(r"category half-range $s_c$")
    ax1.set_ylabel(r"quoted uncertainty $\sigma_i$")
    ax1.set_title("(a)  quoted error vs within-family spread", loc="left")
    ax1.text(0.00103, 0.00125, r"$\sigma_i>s_c$", fontsize=8.6, color="0.4")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=7.9, ncol=3,
               frameon=False, handletextpad=0.2, columnspacing=0.8, borderpad=0.2)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # (b) reporting census
    fields = [("order_stated", "perturbative order"), ("nonpert_stated", "resummation /\nnonpert. treatment"),
              ("mass_scheme_stated", "heavy-quark\nmass definition"), ("scale_evolution_stated", "scale / flavour\nevolution"),
              ("continuation_stated", "continuation\nprescription")]
    vals = [CE["field_counts"][k] for k, _ in fields]
    yy = np.arange(len(fields))[::-1]
    ax2.barh(yy, vals, color="#3b6fb6", height=0.62, edgecolor="#1f3f7a", lw=0.6)
    for yi, v in zip(yy, vals):
        ax2.text(v + 0.6, yi, f"{v}/36", va="center", fontsize=8.6)
    ax2.set_yticks(yy); ax2.set_yticklabels([n for _, n in fields], fontsize=8.6)
    ax2.set_xlim(0, 38)
    ax2.set_xlabel("determinations with field stated (of 36)")
    ax2.set_title("(b)  frame-documentation census", loc="left")
    ax2.text(36.5, 2.35, f"complete tags: {len(CE['complete_frame_entries'])}/36\nmean: {CE['mean_fields_per_entry']:.2f} of 5",
             ha="right", fontsize=8.6, color="#c0392b")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_v2_census.pdf"))
    fig.savefig(os.path.join(FIG, "fig_v2_census.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_forest(); fig_floor(); fig_census()
    print("figures written to", os.path.relpath(FIG, ROOT))
