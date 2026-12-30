"""Generate 3D-style figures for the Route A PLB submission package.

Pure figure-generation script (requires matplotlib + numpy).
All physics labels and numbers are taken from routeA_stage3_report.md
(Sections 1-229) and routeA_verification_output.txt.
"""
import math
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Data: Route A audit tree
# status: pass / tension / nogo
# ---------------------------------------------------------------------------
BRANCHES = [
    ("Anomaly skeleton", "pass", [
        ("3 fixed points -> 3 x 16", "pass"),
        ("SU(5)^3 + U(1)_5 anomalies cancel", "pass"),
        ("Projection: 24_0+1_0 + 3x10_-4", "pass"),
        ("Exact Z2 matter parity", "pass"),
    ]),
    ("Gauge unification", "tension", [
        ("M_GUT ~ 10^16.3 GeV", "pass"),
        ("alpha3 mismatch -0.085", "tension"),
        ("KK towers universal: b=(102,102,102)", "nogo"),
        ("brane kinetic ~0.349%", "tension"),
        ("45/50 threshold fit: free inputs", "tension"),
    ]),
    ("75 vacuum", "nogo", [
        ("T0: trT^2=18, trT^3=24", "pass"),
        ("Exact D-flat: trD^3=0, D^2=I", "nogo"),
        ("V(D)=10 m^2 phi^2 -> runaway", "nogo"),
        ("S,S' pair gives positive quartic", "tension"),
        ("T0 Hessian: 62+ / 12 zero", "tension"),
        ("Global M1/G1 not excluded", "nogo"),
    ]),
    ("DTS and mu", "tension", [
        ("5_H-45_H mixing via 24/75", "pass"),
        ("50-plet 4x4 triplet > threshold", "pass"),
        ("doublet tuning ~5e-15", "tension"),
        ("mu from 75^2 too large", "nogo"),
        ("Z12/75^2 estimate 10^11-12 high", "nogo"),
    ]),
    ("126 and U(1)_5", "nogo", [
        ("bulk 126 -> 10_24+15_-24 only", "nogo"),
        ("1_+40 projected out (40=1 mod 3)", "nogo"),
        ("brane 126+126bar required", "pass"),
        ("SUSY U(1)_5 no-go: soft zero", "nogo"),
        ("zero mode radiatively fragile", "nogo"),
        ("A/m ~20,2 vs gauge ~0.01", "nogo"),
    ]),
    ("Discrete symmetries", "nogo", [
        ("Abelian Z_N: 4 light doublets", "nogo"),
        ("keep <75>: mu & dim5 allowed", "nogo"),
        ("<75> breaks residual Z3", "nogo"),
        ("S3: 5 -> 4, identical copies", "tension"),
        ("S3 3=1+2 -> dim-4 allowed", "nogo"),
        ("A4 excluded; A5/S4 no", "nogo"),
    ]),
    ("Flavor textures", "tension", [
        ("Z12 q=(0,2,4), h=4, k=2", "pass"),
        ("CKM/PMNS existence fits", "tension"),
        ("1% coeff -> ~1 deg CKM", "nogo"),
        ("~7 deg PMNS drift", "nogo"),
        ("normal ordering only", "tension"),
        ("no parameter-free prediction", "nogo"),
    ]),
    ("Proton decay", "tension", [
        ("dim-5 allowed by U(1)_5", "tension"),
        ("chiral suppression c11~1e-9", "pass"),
        ("M_S 0.3-4800 TeV", "tension"),
        ("dim-6 tau ~ 6e36 yr", "pass"),
        ("3x3 RG: O1 offdiag 2.8%", "tension"),
        ("O2,O3 < 1e-25", "pass"),
    ]),
    ("Moduli / cosmology", "nogo", [
        ("one-loop area modulus flat", "nogo"),
        ("racetrack hand-set W0,N", "nogo"),
        ("hand-set uplift -> dS", "tension"),
        ("only MSSM LSP DM", "pass"),
        ("no axion / no accessible singlet", "nogo"),
    ]),
]

COL_THEME = {
    "dark": {
        "bg": "#08111f", "fg": "#e8f3ff", "muted": "#9fb3c8",
        "grid": "#1d3550", "shadow": "#000000",
        "pass": "#37e6a8", "tension": "#ffc857", "nogo": "#ff5c7a",
        "line_root": "#66aaff", "panel": "#0f1d31",
    },
    "light": {
        "bg": "#ffffff", "fg": "#1d2733", "muted": "#5b6b7c",
        "grid": "#d7e0ea", "shadow": "#8a99a8",
        "pass": "#1a9e76", "tension": "#b77900", "nogo": "#cf2e4b",
        "line_root": "#2d5fa7", "panel": "#f3f7fb",
    },
}


def project(x, y, z):
    """Simple isometric/oblique projection: x->x, (y,z)-> compressed depth + height."""
    return x, 0.55 * y + z


def draw_tree(theme="dark", full=True, outfile="no_go_tree_3d_full.png", figsize=(38, 25), dpi=220):
    c = COL_THEME[theme]
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])
    ax.axis("off")
    ax.set_aspect("equal")

    # faint ground-plane ellipses / radial grid for 3D depth
    for rr in np.linspace(2.0, 9.5, 6):
        th = np.linspace(0, 2 * np.pi, 300)
        xs, ys = rr * np.cos(th), 0.55 * rr * np.sin(th)
        ax.plot(xs, ys, color=c["grid"], lw=0.7, alpha=0.35, zorder=0)
    for ang in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        ax.plot([0, 9.6 * np.cos(ang)], [0, 0.55 * 9.6 * np.sin(ang)],
                color=c["grid"], lw=0.5, alpha=0.22, zorder=0)

    # root pedestal
    ax.add_patch(plt.Circle((0, 0), 0.42, color=c["line_root"], alpha=0.18, zorder=1))
    ax.plot([0, 0], [0, 2.4], color=c["line_root"], lw=2.0, alpha=0.25, zorder=1)
    ax.scatter([0], [0], s=420, color=c["line_root"], edgecolor="white", linewidth=1.8, zorder=5)
    ax.text(0, -0.95, "ROOT\nT²/Z₃ SO(10) orbifold GUT", ha="center", va="top",
            color=c["fg"], fontsize=15, fontweight="bold", zorder=10,
            bbox=dict(boxstyle="round,pad=0.45", fc=c["panel"], ec=c["line_root"], lw=1.4, alpha=0.96))

    # assign angular windows to branches
    n = len(BRANCHES)
    window = 2 * np.pi / n
    gap = 0.12 * window
    max_leaves = max(len(b[2]) for b in BRANCHES)
    # global leaf angle list for even distribution
    all_leaf_angles = np.linspace(0, 2 * np.pi, 49, endpoint=False) + np.pi / 2
    leaf_cursor = 0

    for bi, (btitle, bstatus, leaves) in enumerate(BRANCHES):
        ang0 = np.pi / 2 + bi * window
        # hub
        rh = 3.0
        zh = 1.35 + 0.45 * math.sin(2.0 * bi + 0.7)
        hx, hy, hz = rh * math.cos(ang0), rh * math.sin(ang0), zh
        pxh, pyh = project(hx, hy, hz)
        # hub shadow
        sxh, syh = project(hx, hy, 0.0)
        ax.plot([sxh, pxh], [syh, pyh], color=c["shadow"], lw=1.0, alpha=0.20, zorder=1)
        # root -> hub thick branch with glow
        sx0, sy0 = project(0, 0, 0.0)
        ax.plot([sx0, pxh], [sy0, pyh], color=c["line_root"], lw=4.2, alpha=0.20, zorder=2)
        ax.plot([sx0, pxh], [sy0, pyh], color=c["line_root"], lw=1.9, alpha=0.85, zorder=3)
        # hub shadow on ground
        ax.scatter([sxh], [syh], s=80, color=c["shadow"], alpha=0.25, zorder=1)
        ax.scatter([pxh], [pyh], s=260, color=c[bstatus], edgecolor="white", linewidth=1.2, zorder=8)
        ax.text(pxh, pyh + 0.38, btitle, ha="center", va="bottom", color=c["fg"],
                fontsize=10.2 if full else 14, fontweight="bold", zorder=12,
                bbox=dict(boxstyle="round,pad=0.26", fc=c["panel"], ec=c[bstatus], lw=1.0, alpha=0.92))

        # leaves
        k = len(leaves)
        # angular positions inside a window centered on branch
        spread = (window - 2 * gap) * 0.42
        angs = [ang0 + spread * (i - (k - 1) / 2) / max(1, k - 1) for i in range(k)] if k > 1 else [ang0]
        # slight rotation to avoid exact alignment with branches
        for li, (ltext, lstatus) in enumerate(leaves):
            a = angs[li]
            # alternate radii and heights to form shard-like 3D spray
            rl = 7.7 + 0.45 * (li % 2) + 0.18 * ((bi * 3 + li) % 4)
            zl = 0.35 + 0.28 * ((bi + 2 * li) % 6) + 0.18 * (li % 3)
            lx, ly, lz = rl * math.cos(a), rl * math.sin(a), zl
            pxl, pyl = project(lx, ly, lz)
            sxl, syl = project(lx, ly, 0.0)
            # shadow
            ax.plot([sxl, pxl], [syl, pyl], color=c["shadow"], lw=0.6, alpha=0.15, zorder=1)
            # branch line hub -> leaf, with a slight elbow for a sprayed look
            mid_r = 0.58 * rh + 0.42 * rl
            mz = 0.70 * hz + 0.30 * zl
            mx, my = mid_r * math.cos(a + 0.03 * (li - k / 2)), mid_r * math.sin(a + 0.03 * (li - k / 2))
            pmx, pmy = project(mx, my, mz)
            ax.plot([pxh, pmx], [pyh, pmy], color=c[bstatus], lw=1.15, alpha=0.55, zorder=3)
            ax.plot([pmx, pxl], [pmy, pyl], color=c[lstatus], lw=0.95, alpha=0.72, zorder=3)
            ax.scatter([sxl], [syl], s=25, color=c["shadow"], alpha=0.20, zorder=1)
            ax.scatter([pxl], [pyl], s=70 if lstatus == "pass" else (85 if lstatus == "tension" else 105),
                       color=c[lstatus], edgecolor="white", linewidth=0.55, zorder=9, alpha=0.98)

            if full:
                # label radial, aligned outward
                ha = "left" if math.cos(a) >= -0.1 else "right"
                dx = 0.18 * math.cos(a)
                dy = 0.18 * 0.55 * math.sin(a)
                # wrap into two lines for very long labels
                words = ltext.split()
                if len(ltext) > 30:
                    # split at a natural point near middle
                    cut = len(words) // 2
                    ltext2 = " ".join(words[:cut]) + "\n" + " ".join(words[cut:])
                else:
                    ltext2 = ltext
                ax.text(pxl + dx, pyl + dy + 0.08, ltext2, ha=ha, va="center",
                        color=c["fg"], fontsize=5.7, linespacing=0.95, zorder=11,
                        bbox=dict(boxstyle="round,pad=0.16", fc=c["bg"], ec="none", alpha=0.55))
            leaf_cursor += 1

    # legend
    leg_x, leg_y = -10.5, 5.3
    ax.add_patch(FancyBboxPatch((leg_x, leg_y), 4.8, 3.0, boxstyle="round,pad=0.25",
                                fc=c["panel"], ec=c["grid"], lw=1.0, alpha=0.92, zorder=20))
    ax.text(leg_x + 0.25, leg_y + 2.6, "AUDIT STATUS", color=c["fg"], fontsize=11, fontweight="bold", zorder=22)
    for i, (key, lab) in enumerate([("pass", "PASS / consistent"), ("tension", "tension / tuned"), ("nogo", "NO-GO / obstruction")]):
        yy = leg_y + 1.95 - 0.68 * i
        ax.scatter([leg_x + 0.55], [yy], s=90, color=c[key], edgecolor="white", linewidth=0.6, zorder=22)
        ax.text(leg_x + 0.95, yy, lab, color=c["fg"], fontsize=9.2, va="center", zorder=22)

    title = "Route A: 3D no-go audit tree for a T²/Z₃ SO(10) orbifold GUT"
    fig.suptitle(title, color=c["fg"], fontsize=23, fontweight="bold", y=0.975)
    fig.text(0.5, 0.945,
             "Sections 1–234  |  2418 PASS / 0 FAIL  |  every red branch is an explicit PASS check of an obstruction",
             ha="center", color=c["muted"], fontsize=11.5)
    fig.text(0.5, 0.025,
             "Root: three fixed points → three 16 of SO(10).  Branches: structural tests of the minimal completion.  "
             "Leaves: individual no-go / tension / consistency results.",
             ha="center", color=c["muted"], fontsize=9.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.04)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig)
    print("wrote", outpath)


def draw_tree_overview(theme="light", outfile="fig1_PLB_no_go_overview.png", figsize=(16, 10), dpi=300):
    """Compact 3D tree with nine branch hubs and leaf-count badges for the PLB Letter."""
    c = COL_THEME[theme]
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"]); ax.axis("off"); ax.set_aspect("equal")
    for rr in np.linspace(1.5, 8.0, 5):
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(rr * np.cos(th), 0.55 * rr * np.sin(th), color=c["grid"], lw=0.6, alpha=0.55, zorder=0)
    for ang in np.linspace(0, 2 * np.pi, 18, endpoint=False):
        ax.plot([0, 8.1 * np.cos(ang)], [0, 0.55 * 8.1 * np.sin(ang)], color=c["grid"], lw=0.45, alpha=0.45, zorder=0)
    ax.scatter([0], [0], s=300, color=c["line_root"], edgecolor="white", linewidth=1.5, zorder=8)
    ax.text(0, -0.72, "ROOT\nT²/Z₃ SO(10)\n3 fixed points", ha="center", va="top", color=c["fg"],
            fontsize=10.5, fontweight="bold", zorder=12,
            bbox=dict(boxstyle="round,pad=0.35", fc=c["panel"], ec=c["line_root"], lw=1.0, alpha=0.97))
    n = len(BRANCHES)
    for bi, (btitle, bstatus, leaves) in enumerate(BRANCHES):
        ang = np.pi / 2 + bi * 2 * np.pi / n
        rh, zh = 3.1, 1.0 + 0.3 * math.sin(2 * bi + 0.5)
        hx, hy, hz = rh * math.cos(ang), rh * math.sin(ang), zh
        px, py = project(hx, hy, hz)
        sx, sy = project(hx, hy, 0)
        ax.plot([sx, px], [sy, py], color=c["shadow"], lw=1.0, alpha=0.20, zorder=1)
        ax.plot([0, px], [0, py], color=c["line_root"], lw=4.5, alpha=0.16, zorder=2)
        ax.plot([0, px], [0, py], color=c["line_root"], lw=1.7, alpha=0.85, zorder=3)
        ax.scatter([px], [py], s=190, color=c[bstatus], edgecolor="white", linewidth=1.1, zorder=8)
        # spray of miniature leaves as visual shards
        k = len(leaves)
        for li in range(k):
            a2 = ang + 0.14 * (li - (k - 1) / 2)
            rr = 5.1 + 0.35 * (li % 2)
            zz = 0.15 + 0.25 * ((bi + li) % 4)
            lx, ly = project(rr * math.cos(a2), rr * math.sin(a2), zz)
            ax.plot([px, lx], [py, ly], color=c[bstatus], lw=0.55, alpha=0.35, zorder=3)
            ax.scatter([lx], [ly], s=22, color=c[bstatus], alpha=0.8, zorder=6)
        # branch label outside
        lx, ly = project(4.65 * math.cos(ang), 4.65 * math.sin(ang), 1.35 + 0.15 * math.sin(3 * bi))
        ha = "left" if math.cos(ang) >= -0.05 else "right"
        label = f"{btitle}\n{len(leaves)} checks · {bstatus.upper()}"
        ax.text(lx, ly, label, ha=ha, va="center", color=c["fg"], fontsize=8.8, fontweight="bold",
                linespacing=1.02, zorder=11,
                bbox=dict(boxstyle="round,pad=0.25", fc=c["panel"], ec=c[bstatus], lw=0.8, alpha=0.92))
    # legend and footer
    ax.add_patch(FancyBboxPatch((-7.7, 3.8), 3.5, 2.25, boxstyle="round,pad=0.18",
                                fc=c["panel"], ec=c["grid"], lw=0.8, alpha=0.95, zorder=20))
    ax.text(-7.45, 5.55, "STATUS", color=c["fg"], fontsize=8.5, fontweight="bold", zorder=22)
    for i, (key, lab) in enumerate([("pass", "consistent"), ("tension", "tension / tuned"), ("nogo", "no-go")]):
        yy = 5.0 - 0.55 * i
        ax.scatter([-6.95], [yy], s=55, color=c[key], edgecolor="white", linewidth=0.4, zorder=22)
        ax.text(-6.55, yy, lab, color=c["fg"], fontsize=7.5, va="center", zorder=22)
    fig.suptitle("Obstruction tree of the minimal T²/Z₃ SO(10) orbifold GUT", color=c["fg"],
                 fontsize=14, fontweight="bold", y=0.98)
    fig.text(0.5, 0.02, "Detailed leaves: Supplementary Material, Fig. S2.  Red branches denote explicit no-go checks.",
             ha="center", color=c["muted"], fontsize=7.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.06)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig)
    print("wrote", outpath)


def draw_model_skeleton(outfile="figS1_model_skeleton_3d.png"):
    """3D-style geometry + field-content diagram."""
    c = COL_THEME["dark"]
    fig, ax = plt.subplots(figsize=(16, 10), dpi=260)
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"]); ax.axis("off"); ax.set_aspect("equal")
    # hexagonal lattice plane
    for q in range(-2, 3):
        for r in range(-2, 3):
            x = q + 0.5 * r
            y = (math.sqrt(3) / 2) * r
            if x*x + y*y > 16:
                continue
            verts = [(x + math.cos(k*math.pi/3), y + math.sin(k*math.pi/3)) for k in range(7)]
            xs = [v[0] for v in verts]; ys = [0.55*v[1] for v in verts]
            ax.plot(xs, ys, color=c["grid"], lw=0.4, alpha=0.25, zorder=0)
    fixed = [(0.0, 0.0), (1/3, 2/3), (2/3, 1/3)]
    labels = ["FP1: 10+5bar+1", "FP2: 10+5bar+1", "FP3: 10+5bar+1"]
    # bulk cloud / three 10s at z
    for i, (fx, fy) in enumerate(fixed):
        z = 1.8 + 0.25*i
        px, py = project(fx, fy, z)
        sx, sy = project(fx, fy, 0)
        ax.plot([sx, px], [sy, py], color=c["muted"], lw=0.8, alpha=0.4, zorder=1)
        ax.scatter([px], [py], s=240, color=c["pass"] if i == 0 else c["tension"], edgecolor="white", linewidth=1.0, zorder=8)
        ax.text(px + 0.08, py + 0.12, labels[i], color=c["fg"], fontsize=9.4, ha="left", va="bottom", zorder=12,
                bbox=dict(boxstyle="round,pad=0.22", fc=c["panel"], ec=c["grid"], lw=0.7, alpha=0.95))
    # bulk disk with three 10's
    th = np.linspace(0, 2*np.pi, 200)
    ax.plot(1.9*np.cos(th), 0.55*1.9*np.sin(th), color=c["line_root"], lw=1.0, ls="--", alpha=0.6, zorder=2)
    ax.text(0, 1.65, "6D bulk: SO(10) N=(1,1) vector multiplet\n" +
                    r"3 adjoint chiral multiplets -> 3 x $10_{-4}$",
            ha="center", va="bottom", color=c["fg"], fontsize=11, fontweight="bold", zorder=12,
            bbox=dict(boxstyle="round,pad=0.35", fc=c["panel"], ec=c["line_root"], lw=0.9, alpha=0.95))
    ax.text(0, -2.4, "T²/Z₃ orbifold: SO(10) → SU(5) × U(1)_5\n"
                     "fixed-point anomalies cancel; U(1)_5 gives exact Z₂ matter parity",
            ha="center", va="top", color=c["muted"], fontsize=10.5, zorder=12)
    fig.suptitle("Model skeleton: geometry, fixed points, and three-family origin",
                 color=c["fg"], fontsize=17, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.06)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig)
    print("wrote", outpath)


def draw_75_candidates(outfile="figS3_75_vacuum_candidates_3d.png"):
    c = COL_THEME["dark"]
    fig = plt.figure(figsize=(15, 10), dpi=260)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    data = [
        ("T0", 0.3143, 0.0988, -0.47055, c["pass"]),
        ("M1", 0.4411, 0.1947, -0.46759, c["tension"]),
        ("G1", 0.3007, 0.0904, -0.46600, c["tension"]),
        ("Sp(4)", 0.7303, 0.5333, -0.33615, c["nogo"]),
        ("D (flat)", 0.0, 0.0, -0.16667, c["nogo"]),
    ]
    for i, (name, c3, q4, V, col) in enumerate(data):
        ax.bar3d(i - 0.30, 0, 0, 0.60, 0.55, -V, color=col, alpha=0.86,
                 edgecolor="white", linewidth=0.5)
    ax.set_xticks(np.arange(len(data)))
    ax.set_xticklabels([f"{d[0]}\nV={d[3]:.5f}" for d in data], color=c["fg"], fontsize=8.2)
    ax.set_yticks([])
    ax.set_zlabel(r"$-V_{\rm eff}$", color=c["fg"], labelpad=10)
    ax.tick_params(colors=c["muted"], labelsize=8)
    ax.xaxis.pane.set_facecolor("#0f1d31"); ax.yaxis.pane.set_facecolor("#0f1d31"); ax.zaxis.pane.set_facecolor("#0f1d31")
    ax.xaxis.pane.set_edgecolor(c["grid"]); ax.yaxis.pane.set_edgecolor(c["grid"]); ax.zaxis.pane.set_edgecolor(c["grid"])
    ax.view_init(elev=22, azim=-48)
    ax.set_title("75-direction vacuum candidates: invariants and stabilized energy", color=c["fg"], fontsize=15, pad=20)
    fig.text(0.5, 0.025, "At (A,C)=(5,1.5); full-space Hessian at T0: 12 SM zeros + 62 positive modes; global M1/G1 not excluded.",
             ha="center", color=c["muted"], fontsize=9.5)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig); print("wrote", outpath)


def draw_126_projection(outfile="figS4_126_projection_3d.png"):
    c = COL_THEME["dark"]
    fig = plt.figure(figsize=(14, 9), dpi=260)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    comps = [("1+40", 1, 40 % 3, False), ("5bar+8", 5, 8 % 3, False), ("10+24", 10, 24 % 3, True),
             ("15-24", 15, -24 % 3, True), ("45-8", 45, -8 % 3, False), ("50bar+8", 50, 8 % 3, False)]
    xs = np.arange(len(comps))
    for i, (name, dim, mod, surv) in enumerate(comps):
        col = c["pass"] if surv else c["nogo"]
        ax.bar3d(i - 0.32, 0, 0, 0.64, 0.6, dim, color=col, alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{name}\ndim={dim}" for name, dim, mod, surv in comps], color=c["fg"], fontsize=8.2)
    ax.set_yticks([]); ax.set_zlabel("dimension", color=c["fg"], labelpad=8)
    ax.tick_params(colors=c["muted"], labelsize=8)
    ax.xaxis.pane.set_facecolor("#0f1d31"); ax.yaxis.pane.set_facecolor("#0f1d31"); ax.zaxis.pane.set_facecolor("#0f1d31")
    ax.xaxis.pane.set_edgecolor(c["grid"]); ax.yaxis.pane.set_edgecolor(c["grid"]); ax.zaxis.pane.set_edgecolor(c["grid"])
    ax.view_init(elev=20, azim=-42)
    ax.set_title("Bulk 126 under the T²/Z₃ projection: only 10+24 and 15-24 survive", color=c["fg"], fontsize=14, pad=20)
    fig.text(0.5, 0.02, "Red: projected out. The SM singlet 1+40 has 40 mod 3 = 1: bulk seesaw and U(1)_5 breaking are impossible.",
             ha="center", color=c["muted"], fontsize=9.5)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig); print("wrote", outpath)


def draw_proton_bounds(outfile="figS5_proton_decay_bounds_3d.png"):
    c = COL_THEME["dark"]
    fig = plt.figure(figsize=(14, 9), dpi=260)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    tb = [3, 5, 10, 30, 50]
    ms = [28.9, 70.4, 265.7, 2349.0, 6515.6]
    xs = np.arange(len(tb))
    for i, (t, m) in enumerate(zip(tb, ms)):
        col = c["pass"] if m < 100 else (c["tension"] if m < 1000 else c["nogo"])
        ax.bar3d(i - 0.30, 0, 0, 0.60, 0.65, math.log10(m), color=col, alpha=0.84, edgecolor="white", linewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"tanβ={t}\n{m:.1f} TeV" for t, m in zip(tb, ms)], color=c["fg"], fontsize=8.2)
    ax.set_yticks([]); ax.set_zlabel("log10(M_S / TeV)", color=c["fg"], labelpad=9)
    ax.tick_params(colors=c["muted"], labelsize=8)
    ax.xaxis.pane.set_facecolor("#0f1d31"); ax.yaxis.pane.set_facecolor("#0f1d31"); ax.zaxis.pane.set_facecolor("#0f1d31")
    ax.xaxis.pane.set_edgecolor(c["grid"]); ax.yaxis.pane.set_edgecolor(c["grid"]); ax.zaxis.pane.set_edgecolor(c["grid"])
    ax.view_init(elev=22, azim=-42)
    ax.set_title("Dim-5 proton decay: lower bound on the superpartner scale", color=c["fg"], fontsize=14, pad=20)
    fig.text(0.5, 0.02, "Benchmark Abar=0.1, lightest color triplet 0.618 M_GUT; M_S lower bound scales as 1/sin^2(2β).",
             ha="center", color=c["muted"], fontsize=9.5)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig); print("wrote", outpath)


def draw_audit_workload(outfile="figS6_audit_workload_3d.png"):
    """3D workload map: every section's PASS count, showing 234 sections / 2418 checks."""
    c = COL_THEME["dark"]
    logpath = os.path.normpath(os.path.join(HERE, "..", "logs", "routeA_verification_output.txt"))
    text = open(logpath, encoding="utf-8").read()
    secs = list(re.finditer(r"^SECTION (\d+)\. (.*)$", text, re.M))
    counts = []
    for i, m in enumerate(secs):
        block = text[m.end():secs[i + 1].start() if i + 1 < len(secs) else len(text)]
        counts.append(block.count("[PASS]"))
    fig = plt.figure(figsize=(17, 10), dpi=260)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    cmap = plt.get_cmap("plasma")
    mx = max(counts)
    for i, n in enumerate(counts):
        col = cmap(0.20 + 0.75 * n / mx)
        ax.bar3d(i - 0.38, 0, 0, 0.76, 0.65, n, color=col, alpha=0.88,
                 edgecolor="none", linewidth=0.0)
    ax.set_xlim(-1, len(counts) + 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, mx + 4)
    ax.set_xlabel("section order (1–229)", color=c["fg"], labelpad=12)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.set_zlabel("PASS assertions per section", color=c["fg"], labelpad=10)
    ax.tick_params(colors=c["muted"], labelsize=8)
    ax.xaxis.pane.set_facecolor("#0f1d31"); ax.yaxis.pane.set_facecolor("#0f1d31"); ax.zaxis.pane.set_facecolor("#0f1d31")
    ax.xaxis.pane.set_edgecolor(c["grid"]); ax.yaxis.pane.set_edgecolor(c["grid"]); ax.zaxis.pane.set_edgecolor(c["grid"])
    ax.view_init(elev=27, azim=-58)
    ax.set_title("Route A audit workload: 234 sections, 2418 PASS assertions, 0 FAIL",
                 color=c["fg"], fontsize=16, pad=20)
    fig.text(0.5, 0.025,
             "Each bar is one independent verification Section in verify_routeA.py (34,764 lines, 257 top-level functions; full log 763,180 bytes).",
             ha="center", color=c["muted"], fontsize=9.5)
    outpath = os.path.join(OUT, outfile)
    fig.savefig(outpath, facecolor=c["bg"], bbox_inches="tight")
    plt.close(fig); print("wrote", outpath)


def draw_joint_squeeze(outfile="fig2_PLB_joint_squeeze"):
    """Three-panel audited squeeze plot: vacuum island, singlet floor, proton decay."""
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=240)
    fig.patch.set_facecolor("white")
    # Panel (a): negative-branch island vs perturbativity ceilings
    ax = axes[0]
    A = np.array([5.0, 7.0, 10.0, 50.0, 500.0, 1e6])
    Cedge = np.array([1.0440347, 0.7425046, 0.5823242, 0.4345899, 0.4284962, 0.4284346])
    xp = np.log10(A)
    ax.plot(xp, Cedge, "o-", color="#1f4e79", lw=2.2, ms=5, label=r"$C_{\rm edge}(A)$ (negative $m_{75}^2$)")
    ax.fill_between(xp, Cedge, 2.3, color="#1f4e79", alpha=0.12, label=r"$T_0$ island ($C>C_{\rm edge}$)")
    ax.axhline(0.122132, color="#c0392b", ls="--", lw=2, label=r"$\lambda^2_{\max}$ at $10M_{\rm GUT}$")
    ax.axhline(0.053493, color="#e67e22", ls=":", lw=2, label=r"$\lambda^2_{\max}$ at $M_{\rm Pl}$")
    ax.axhspan(0, 0.122132, color="#c0392b", alpha=0.08)
    ax.plot([np.log10(6.11)], [0.0205], "*", color="#27ae60", ms=13, label=r"positive branch ($6.36\%$ tuned)")
    ax.set_xlabel(r"$\log_{10} A$", fontsize=11)
    ax.set_ylabel(r"$C=\lambda^2 r/(1+r)$", fontsize=11)
    ax.set_ylim(0, 2.25)
    ax.set_title("(a) 75 vacuum island vs perturbativity", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    # Panel (b): positive branch singlet mass floor
    ax = axes[1]
    C0 = 0.0205
    lam = np.linspace(math.sqrt(C0) + 0.003, 0.60, 400)
    r = C0 / (lam ** 2 - C0)
    mz = np.sqrt(r)
    ax.plot(lam, mz, color="#8e44ad", lw=2.4)
    l10 = 0.349474333
    lpl = 0.23128542
    ax.axvline(l10, color="#c0392b", ls="--", lw=1.8, label=r"$\lambda_{\max}(10M_{\rm GUT})$")
    ax.axvline(lpl, color="#e67e22", ls=":", lw=1.8, label=r"$\lambda_{\max}(M_{\rm Pl})$")
    m10 = math.sqrt(C0 / (l10 ** 2 - C0))
    mpl = math.sqrt(C0 / (lpl ** 2 - C0))
    ax.axhline(m10, color="#2c3e50", ls="-.", lw=1.4, label=rf"$m_S/M_{{\rm GUT}}\geq {m10:.3f}$")
    ax.plot([l10, lpl], [m10, mpl], "o", color="#c0392b", ms=7)
    ax.fill_betweenx([0, 3.5], 0.12, l10, color="#27ae60", alpha=0.07)
    ax.set_xlim(0.12, 0.55)
    ax.set_ylim(0, 3.5)
    ax.set_xlabel(r"singlet coupling $\lambda$", fontsize=11)
    ax.set_ylabel(r"$m_S/M_{\rm GUT}$", fontsize=11)
    ax.set_title(r"(b) Positive branch: $m_S$ floor", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    # Panel (c): proton decay bound
    ax = axes[2]
    tb = np.array([3.0, 5.0, 10.0, 30.0, 50.0])
    ms = np.array([0.7719, 2.859, 20.97, 637.88, 4792.19])
    ax.loglog(tb, ms, "s-", color="#b03a2e", lw=2.2, ms=6, label=r"$\tan\beta$ vs required $M_S$")
    ax.axhline(100.0, color="#1f4e79", ls="--", lw=1.8, label=r"$M_S=100$ TeV")
    ax.fill_between(tb, 0.05, ms, color="#b03a2e", alpha=0.10)
    ax.set_xlabel(r"$\tan\beta$", fontsize=11)
    ax.set_ylabel(r"conservative $M_S$ lower bound [TeV]", fontsize=11)
    ax.set_title("(c) Dim-5 proton decay squeeze", fontsize=12, fontweight="bold")
    ax.set_xlim(2.5, 60)
    ax.set_ylim(0.05, 2e4)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    fig.text(0.5, 0.005,
             "All curves use audited values: Sections 230-231 (75 vacuum/perturbativity), 223 (proton decay), 232 (F-term completion).",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("pdf", "png"):
        outpath = os.path.join(OUT, outfile + "." + ext)
        fig.savefig(outpath, facecolor="white", bbox_inches="tight")
        print("wrote", outpath)
    plt.close(fig)


if __name__ == "__main__":
    draw_tree("dark", full=True, outfile="figS2_no_go_tree_3d_full.png", figsize=(30, 20), dpi=200)
    draw_tree("dark", full=False, outfile="figS2b_no_go_tree_3d_branches.png", figsize=(30, 20), dpi=220)
    draw_tree_overview("light", outfile="fig1_PLB_no_go_overview.png")
    draw_model_skeleton("figS1_model_skeleton_3d.png")
    draw_75_candidates("figS3_75_vacuum_candidates_3d.png")
    draw_126_projection("figS4_126_projection_3d.png")
    draw_proton_bounds("figS5_proton_decay_bounds_3d.png")
    draw_audit_workload("figS6_audit_workload_3d.png")
    draw_joint_squeeze("fig2_PLB_joint_squeeze")