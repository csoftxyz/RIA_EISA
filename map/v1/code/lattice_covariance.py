#!/usr/bin/env python3
"""
lattice_covariance.py -- "true covariance" versus half-range proxy for the lattice family.

The 36-entry compilation contains one lattice entry (FLAG 2021, 0.1184 +- 0.0008).
Its frame scale in the paper is the half-range s_c = 0.000445 of the five FLAG 2021
pre-averages ("sub-classes") quoted in the PDG 2024 Review, Sec. 9.4.7:

    step scaling                         0.11848 +- 0.00081
    potential at short distances         0.11782 +- 0.00165
    Wilson loops                         0.11871 +- 0.00128
    heavy-quark current two-point fns    0.11826 +- 0.00200
    light-quark vacuum polarization      0.11863 +- 0.00133

The PDG text notes that the combined error of the pre-averages is 0.0006 while the
FLAG estimate uses 0.0008 (the step-scaling error), because the sub-class errors are
dominated by a common perturbative-truncation error.  We model the five sub-classes
with an equicorrelated covariance

    C(rho) = (1 - rho) diag(sigma_i^2) + rho sigma sigma^T ,     0 <= rho < 1,

compute the weighted-average error sigma_w(rho) = (1^T C^-1 1)^(-1/2), show that it
is maximal at rho = 0.5 with sigma_w = 0.000783 (0.0008 to 2%), and identify the
correlated part rho sigma sigma^T as the frame term.  Its BLUE floor is
sqrt(rho) * sum(sigma^2) / sum(sigma) (closed form, checked against a pseudo-inverse).

Four treatments of the lattice family are then propagated to the all-entry floor
posterior and to alpha_s (the 35 non-lattice entries keep the hierarchical posterior
of theory_covariance.py):

  1. single entry, tau_lat = s_c = 0.000445            (paper baseline)
  2. five sub-classes, rho = 0.5                       (true covariance, FLAG error)
  3. five sub-classes, independent (rho = 0)           (no lattice frame term)
  4. single entry, tau_lat = 0.0008                    (frame = quoted, upper benchmark)

Outputs: outputs/lattice_covariance_results.json
Checks:  C50-C53.
"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize_scalar

import theory_covariance as TC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs", "lattice_covariance_results.json")

# FLAG 2021 pre-averages ("sub-classes") as printed in PDG 2024, Sec. 9.4.7
SUBCLASS = [
    ("step scaling", 0.11848, 0.00081),
    ("potential", 0.11782, 0.00165),
    ("Wilson loops", 0.11871, 0.00128),
    ("heavy-quark current", 0.11826, 0.00200),
    ("vacuum polarization", 0.11863, 0.00133),
]
A5 = np.array([x[1] for x in SUBCLASS])
S5 = np.array([x[2] for x in SUBCLASS])
ONE5 = np.ones(5)
RHO_MATCH = 0.5
FLAG_ERR = 0.0008
TAU_TARGET = 0.000118        # 0.1% of alpha_s = 0.118


def cov(rho):
    return (1.0 - rho) * np.diag(S5 ** 2) + rho * np.outer(S5, S5)


def weighted(rho):
    """Weighted-average value and error of the five sub-classes under C(rho)."""
    Ci = np.linalg.inv(cov(rho))
    q = float(ONE5 @ Ci @ ONE5)
    return float(ONE5 @ Ci @ A5) / q, 1.0 / np.sqrt(q)


def frame_floor(rho, numeric=False):
    """BLUE floor of the correlated part rho sigma sigma^T."""
    if numeric:
        Cf = rho * np.outer(S5, S5)
        return 1.0 / np.sqrt(float(ONE5 @ np.linalg.pinv(Cf) @ ONE5))
    return float(np.sqrt(rho) * np.sum(S5 ** 2) / np.sum(S5))


def main():
    TC.data, TC.lat = TC.load()
    res = {"subclasses": [dict(name=n, value=v, err=e) for n, v, e in SUBCLASS]}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        ok = ok and bool(cond)
        res["checks"][cid] = dict(name=name, pass_ok=bool(cond), detail=detail)
        print(("PASS " if cond else "FAIL ") + cid, name, "|", detail)

    res["checks"] = {}

    # C50: half-range of the sub-classes reproduces the paper value
    sc = float((A5.max() - A5.min()) / 2.0)
    check("C50", "half-range of 5 FLAG sub-classes equals tau_lat = 0.000445",
          abs(sc - TC.TAU_LAT) < 1e-9, "half-range = %.6f (paper %.6f)" % (sc, TC.TAU_LAT))

    # C51: equicorrelated weighted error peaks at rho = 0.5 and matches FLAG 0.0008
    opt = minimize_scalar(lambda r: -weighted(r)[1], bounds=(0.05, 0.95), method="bounded")
    rho_max, e_max = float(opt.x), float(-opt.fun)
    e0 = weighted(0.0)[1]
    e5 = weighted(RHO_MATCH)[1]
    check("C51", "equicorrelated error maximal near rho = 0.5; matches FLAG 0.0008",
          abs(rho_max - RHO_MATCH) < 0.02 and abs(e5 / FLAG_ERR - 1) < 0.03,
          "rho_max = %.3f, sigma_w = %.6f (%.1f%% below FLAG 0.0008); independent %.6f"
          % (rho_max, e5, 100 * (1 - e5 / FLAG_ERR), e0))

    # C52: closed-form frame floor equals pseudo-inverse evaluation
    fa, fn = frame_floor(RHO_MATCH), frame_floor(RHO_MATCH, numeric=True)
    check("C52", "frame floor = sqrt(rho) sum(sigma^2)/sum(sigma) = block pseudo-inverse",
          abs(fa / fn - 1) < 1e-10, "analytic %.6f, pinv %.6f" % (fa, fn))

    # posterior of the 35 non-lattice entries (hierarchical, primary prior)
    S = TC.sample(TC.hn(TC.B_ANCHOR))
    fl = S["floor"]                               # 5e4 draws, non-lattice floor
    alphas = np.linspace(TC.ALPHA_LO, TC.ALPHA_HI, TC.NA)
    taus = np.linspace(0.0, TC.TMAX, TC.NT)
    Lg = TC.log_marg_alpha(TC.data, alphas, taus, TC.hn(TC.B_ANCHOR))
    w = np.exp(Lg - Lg.max()); w /= w.sum()

    def all_alpha(mL, sdL):
        ww = w * np.exp(-0.5 * (mL - alphas) ** 2 / sdL ** 2)
        ww /= ww.sum()
        m = float((ww * alphas).sum())
        return m, float(np.sqrt((ww * (alphas - m) ** 2).sum()))

    m5, s5 = weighted(RHO_MATCH)
    m0, s0 = weighted(0.0)
    aL, sL = TC.lat
    treatments = [
        ("single entry, tau_lat = s_c (baseline)", TC.TAU_LAT, aL, float(np.hypot(sL, TC.TAU_LAT))),
        ("five sub-classes, equicorrelated (rho = 0.5)", frame_floor(RHO_MATCH), m5, s5),
        ("five sub-classes, independent (rho = 0)", None, m0, s0),
        ("single entry, tau_lat = 0.0008 (frame = quoted)", FLAG_ERR, aL, float(np.hypot(sL, FLAG_ERR))),
    ]
    plug_nl = 0.0006482075224949484             # non-lattice plug-in floor (paper Sec. II D)
    rows = []
    for name, Lam, mL, sdL in treatments:
        f = fl if Lam is None else 1.0 / np.sqrt(1.0 / fl ** 2 + 1.0 / Lam ** 2)
        plug = plug_nl if Lam is None else 1.0 / np.sqrt(1.0 / plug_nl ** 2 + 1.0 / Lam ** 2)
        am, asd = all_alpha(mL, sdL)
        rows.append(dict(name=name,
                         lat_floor=(None if Lam is None else float(Lam)),
                         lat_mean=float(mL), lat_err=float(sdL),
                         floor_median=float(np.median(f)), floor_q16=float(np.percentile(f, 16)),
                         floor_q84=float(np.percentile(f, 84)), floor_q975=float(np.percentile(f, 97.5)),
                         p_gt_target=float((f > TAU_TARGET).mean()),
                         floor_plug=float(plug), alpha_mean=am, alpha_sd=asd))
    res["treatments"] = rows

    meds = [r["floor_median"] / 0.118 for r in rows]
    ps = [r["p_gt_target"] for r in rows]
    as_ = [r["alpha_mean"] for r in rows]
    base = rows[0]
    # C53: conclusion insensitive to the lattice treatment
    cond = (min(meds) > 0.0018 and max(meds) < 0.0024 and min(ps) > 0.70 and max(ps) < 0.80
            and max(abs(x - base["alpha_mean"]) for x in as_) < 0.0006)
    check("C53", "all-entry floor and alpha consistent across the four lattice treatments",
          cond,
          "floor median %.2f-%.2f%%; P(>0.1%%) %.2f-%.2f; alpha %.5f-%.5f vs baseline %.5f+-%.5f"
          % (100 * min(meds), 100 * max(meds), min(ps), max(ps), min(as_), max(as_),
             base["alpha_mean"], base["alpha_sd"]))
    res["all_pass"] = bool(ok)
    res["summary"] = dict(floor_pct=[100 * m for m in meds], p_gt=ps, alpha=as_)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT), "| all_pass =", res["all_pass"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()