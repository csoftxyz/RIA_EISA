#!/usr/bin/env python3
"""make_rawfit_figure.py -- Fig. 7: independent closure fit from raw ALEPH
event-shape moments (HEPData 12794).  (a) <1-T> vs sqrt(s); (b) <C> vs sqrt(s);
(c) pulls of the 16 points.  Writes figures/fig_rawfit.{pdf,png}."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import event_shape_rawfit as es

plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.8,
                     "ytick.labelsize": 7.8, "legend.fontsize": 7.0, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "savefig.bbox": "tight", "savefig.dpi": 220})
D = json.load(open(os.path.join(ROOT, "outputs", "event_shape_rawfit.json")))
F = D["fit"]; asv, a0v = F["alpha_s_MZ"], F["alpha0_2GeV"]
T = np.array(D["data"]["tau"]); C = np.array(D["data"]["C"])
E = T[:, 0]
q = np.linspace(88, 210, 200)
mt = [es.pred(asv, a0v, x, "tau") for x in q]
mc = [es.pred(asv, a0v, x, "C") for x in q]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95))
for ax, dat, mod, lab, col in ((ax1, T, mt, r"$1-T$ mean", "#1f5fa8"),
                                (ax2, C, mc, r"$C$ mean", "#d97706")):
    ax.errorbar(dat[:, 0], dat[:, 1], yerr=np.hypot(dat[:, 2], dat[:, 3]), fmt="o", ms=4.0,
                color=col, ecolor=col, elinewidth=0.8, capsize=1.8, label="ALEPH raw distributions", zorder=3)
    ax.plot(q, mod, "-", color="#222222", lw=1.4, label=r"NNLO + dispersive ($\alpha_s,\alpha_0$ fit)")
    ax.set_xlabel(r"$\sqrt{s}$ [GeV]"); ax.set_ylabel(lab)
    ax.set_xlim(86, 212); ax.grid(alpha=0.22, lw=0.5)
    ax.legend(loc="upper right", frameon=False)
ax1.set_title("(a) Thrust mean", loc="left", fontsize=9.2)
ax2.set_title("(b) C-parameter mean", loc="left", fontsize=9.2)
ax2.text(0.04, 0.08, r"$\alpha_s(M_Z)=%.4f\pm%.4f$" % (asv, F["alpha_s_err"]) + "\n" +
         r"$\chi^2/\mathrm{dof}=%.1f/%d$" % (F["chi2"], F["dof"]), transform=ax2.transAxes, fontsize=7.4)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "fig_rawfit.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "fig_rawfit.png"))
print("wrote figures/fig_rawfit.pdf/png")
