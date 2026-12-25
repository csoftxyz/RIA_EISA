#!/usr/bin/env python3
"""
partition_sensitivity.py -- the convention floor as a function of how the 35 non-lattice
entries are grouped into families (Limitation (vii) of the paper, turned into numbers).

Schemes (all on the 35 non-lattice entries of the PDG 2024 compilation):
  P6  six PDG sub-fields (paper baseline): tau, QQbar, PDF, jets, hadron, EW
  P5  five: PDF + hadron colliders merged (the merge the PDG Review itself tests)
  P4  four "method classes": {tau + EW}, {QQbar}, {PDF + hadron}, {jets}
  P2  two: {tau + EW}, {QQbar + PDF + jets + hadron}
  P1  one: all 35 entries in a single family

For every scheme we report
  (a) the plug-in half-range floor (sigma_floor = (sum_f 1/s_c,f^2)^(-1/2)) and the
      frame-aligned BLUE alpha_s with its quoted/frame split;
  (b) the hierarchical floor posterior of theory_covariance.py with the same
      theory-anchored priors;  a merged family inherits b = sqrt(sum_i b_i^2) of
      its constituents (priors add in quadrature);
  (c) the posterior probability P(floor > 0.1%).

P6 reproduces the primary result of theory_covariance.py exactly (same grids, same
seed, same priors) and is asserted in C54.

Outputs: outputs/partition_sensitivity_results.json
Checks:  C54-C57.
"""
import json, os, sys
import numpy as np

import theory_covariance as TC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs", "partition_sensitivity_results.json")

SEED = 20261223
NSAMP = 50000
TARGET = 0.000118            # 0.1% of alpha_s = 0.118

SCHEMES = {
    "P6": {"tau": ["tau"], "QQbar": ["QQbar"], "PDF": ["PDF"], "jets": ["jets"],
           "hadron": ["hadron"], "EW": ["EW"]},
    "P5": {"tau": ["tau"], "QQbar": ["QQbar"], "PDF+hadron": ["PDF", "hadron"],
           "jets": ["jets"], "EW": ["EW"]},
    "P4": {"low-Q2+EW": ["tau", "EW"], "QQbar": ["QQbar"], "PDF+hadron": ["PDF", "hadron"],
           "jets": ["jets"]},
    "P2": {"low-Q2+EW": ["tau", "EW"], "heavy+collider": ["QQbar", "PDF", "jets", "hadron"]},
    "P1": {"all": ["tau", "QQbar", "PDF", "jets", "hadron", "EW"]},
}
LABEL = {
    "P6": "6 (PDG sub-fields; baseline)",
    "P5": "5 (PDF $+$ hadron merged)",
    "P4": "4 (method classes)",
    "P2": "2 (low-$Q^2$+EW; rest)",
    "P1": "1 (all 35 non-lattice entries)",
}


def build(scheme):
    data, bmap = {}, {}
    for g, cs in scheme.items():
        a = np.concatenate([TC.data[c][0] for c in cs])
        s = np.concatenate([TC.data[c][1] for c in cs])
        data[g] = (a, s)
        bmap[g] = float(np.sqrt(sum(TC.B_ANCHOR[c] ** 2 for c in cs)))
    return data, bmap


def plug(data):
    """Plug-in half-range floor and frame-aligned BLUE alpha_s."""
    sc = {g: TC.half_range(a) for g, (a, s) in data.items()}
    fl = 1.0 / np.sqrt(sum(1.0 / v ** 2 for v in sc.values() if v > 0))
    num = den = 0.0
    for g, (a, s) in data.items():
        n = len(a)
        C = np.diag(s ** 2) + sc[g] ** 2 * np.ones((n, n))
        Ci = np.linalg.inv(C)
        o = np.ones(n)
        num += o @ Ci @ a
        den += o @ Ci @ o
    return sc, float(fl), float(num / den), float(1.0 / np.sqrt(den))


def hierarchical(data, bmap, seed=SEED, N=NSAMP):
    """Same discretized posterior as theory_covariance.sample, for an arbitrary partition."""
    rng = np.random.default_rng(seed)
    taus = np.linspace(0.0, TC.TMAX, TC.NT)
    alphas = np.linspace(TC.ALPHA_LO, TC.ALPHA_HI, TC.NA)
    prior = dict(bmap, _kind="hn")
    L = np.zeros(len(alphas))
    for g, (a, s) in data.items():
        m = TC.loglik(a, s, alphas, taus) + TC.log_prior(taus, prior[g])[None, :]
        mx = m.max(1)
        L += mx + np.log(np.trapz(np.exp(m - mx[:, None]), taus, axis=1))
    w = np.exp(L - L.max())
    edge = float(max(w[0], w[-1]) / w.max())
    w = w / w.sum()
    am = float((w * alphas).sum())
    asd = float(np.sqrt((w * (alphas - am) ** 2).sum()))
    cdf = np.cumsum(w); cdf /= cdf[-1]
    ial = np.searchsorted(cdf, rng.random(N)).clip(0, len(alphas) - 1)
    inv = np.zeros(N)
    tmed = {}
    for g, (a, s) in data.items():
        m = TC.loglik(a, s, alphas, taus) + TC.log_prior(taus, prior[g])[None, :]
        m -= m.max(1, keepdims=True)
        ww = np.exp(m)
        cw = np.cumsum(ww, axis=1); cw /= cw[:, -1:]
        out = np.empty(N)
        for i in np.unique(ial):
            sel = ial == i
            out[sel] = taus[np.searchsorted(cw[i], rng.random(int(sel.sum()))).clip(0, len(taus) - 1)]
        tmed[g] = float(np.median(out))
        inv += 1.0 / np.maximum(out, 1e-9) ** 2
    fl = 1.0 / np.sqrt(inv)
    return dict(floor_median=float(np.median(fl)), floor_q16=float(np.percentile(fl, 16)),
                floor_q84=float(np.percentile(fl, 84)), floor_q975=float(np.percentile(fl, 97.5)),
                p_gt_target=float((fl > TARGET).mean()),
                alpha_mean=am, alpha_sd=asd, edge_mass=edge, tau_median=tmed)


def main():
    TC.data, TC.lat = TC.load()
    res = {"checks": {}, "schemes": {}}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        ok = ok and bool(cond)
        res["checks"][cid] = dict(name=name, pass_ok=bool(cond), detail=detail)
        print(("PASS " if cond else "FAIL ") + cid, name, "|", detail)

    rows = {}
    for key, scheme in SCHEMES.items():
        data, bmap = build(scheme)
        sc, fl, al, err = plug(data)
        h = hierarchical(data, bmap)
        rows[key] = dict(label=LABEL[key], n_fam=len(scheme), s_c=sc, floor_plug=fl,
                         alpha_plug=al, alpha_plug_err=err, b=bmap, **h)
        print("%s  plug floor %.3f%%  hier median %.3f (q16 %.3f, q84 %.3f, q975 %.3f) P %.3f  alpha %.5f +- %.5f"
              % (key, 100 * fl / 0.118, h["floor_median"] * 1e3, h["floor_q16"] * 1e3,
                 h["floor_q84"] * 1e3, h["floor_q975"] * 1e3, h["p_gt_target"],
                 h["alpha_mean"], h["alpha_sd"]))
    res["schemes"] = rows

    # C54: P6 reproduces the primary hierarchical result
    prim = json.load(open(os.path.join(ROOT, "outputs", "theory_covariance_results.json")))["primary"]
    p6 = rows["P6"]
    d = abs(p6["floor_median"] - prim["median"]) / prim["median"]
    dp = abs(p6["p_gt_target"] - prim["p_gt_target"])
    check("C54", "P6 reproduces the primary hierarchical floor posterior",
          d < 2e-3 and dp < 5e-3,
          "median %.6f vs %.6f (rel %.1e); P %.4f vs %.4f; alpha %.5f vs %.5f"
          % (p6["floor_median"], prim["median"], d, p6["p_gt_target"], prim["p_gt_target"],
             p6["alpha_mean"], prim["alpha_mean"]))

    # C55: floor never falls below the target: every partition has P(>0.1%) >= 0.70
    ps = [rows[k]["p_gt_target"] for k in SCHEMES]
    check("C55", "P(floor > 0.1%) >= 0.70 for every partition",
          min(ps) >= 0.70, "min %.3f (P6), max %.3f (P1)" % (min(ps), max(ps)))

    # C56: merging families raises the floor (medians ordered P1 > P2 > P4 > P5 > P6)
    order = ["P1", "P2", "P4", "P5", "P6"]
    med = [rows[k]["floor_median"] for k in order]
    mono = all(med[i] > med[i + 1] for i in range(len(med) - 1))
    check("C56", "hierarchical floor median rises as families are merged",
          mono, "medians (x1e-3) " + ", ".join("%s %.3f" % (k, rows[k]["floor_median"] * 1e3) for k in order))

    # C57: same ordering for the plug-in floor; 6-family is the least conservative
    fl = [rows[k]["floor_plug"] for k in order]
    mono2 = all(fl[i] > fl[i + 1] for i in range(len(fl) - 1))
    check("C57", "plug-in floor rises as families are merged (P6 lowest)",
          mono2, "plug-in (x1e-3) " + ", ".join("%s %.3f" % (k, rows[k]["floor_plug"] * 1e3) for k in order))

    res["all_pass"] = bool(ok)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT), "| all_pass =", res["all_pass"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()