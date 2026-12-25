#!/usr/bin/env python3
"""
event_shape_rawfit.py -- independent closure fit of alpha_s(M_Z) and the
dispersive power-correction parameter alpha_0 from raw ALEPH event-shape
distributions (HEPData record 12794, DOI 10.17182/hepdata.12794.v1).

Data: THRUST / 1-THRUST (Tables 54-61) and C-PARAMETER (Tables 86-93) at the
eight ALEPH energies 91.2, 133, 161, 172, 183, 189, 200, 206 GeV.  For each
energy the mean <tau> and <C> are computed from the published normalized
distributions (bin centre, width).  The statistical uncertainty is propagated
bin-by-bin; the systematic uncertainty is the linear sum of the bin systematics
(fully correlated within a distribution), which reproduces the published
Table 53 means and errors.

Theory: NNLO event-shape moments (Kardos, Somogyi, Verbytskyi, arXiv:2009.00281,
Table 1: A0, B0, C0) with two-loop running and the dispersive power correction
<O>_had = <O>_pert + a_O P, P = (4 C_F / pi^2) M (mu_I/Q) [alpha_0 - alpha_s
- K alpha_s^2/(2 pi)], a_{1-T}=2, a_C=3 pi, M=1.49, mu_I=2 GeV, K=3.454,
C_F=4/3.  Fit parameters: alpha_s(M_Z), alpha_0(2 GeV).

Outputs: outputs/event_shape_rawfit.json, generated/tableS9.tex
Checks:  C66-C70.
"""
import os, re, json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "aleph_raw")
OUT = os.path.join(ROOT, "outputs", "event_shape_rawfit.json")
TAB = os.path.join(ROOT, "generated", "tableS9.tex")

E8 = [91.2, 133.0, 161.0, 172.0, 183.0, 189.0, 200.0, 206.0]
TAB_T = {54: 91.2, 55: 133.0, 56: 161.0, 57: 172.0, 58: 183.0, 59: 189.0, 60: 200.0, 61: 206.0}
TAB_C = {86: 91.2, 87: 133.0, 88: 161.0, 89: 172.0, 90: 183.0, 91: 189.0, 92: 200.0, 93: 206.0}
MZ, NF = 91.1876, 5
B0 = 11.0 - 2.0 * NF / 3.0
B1 = 102.0 - 38.0 * NF / 3.0
COEF = {"tau": (2.1034701, 44.999, 979.6), "C": (8.6378902, 172.859, 3525.0)}
AO = {"tau": 2.0, "C": 3.0 * np.pi}
K_CMW, M_DISP, MU_I = 3.454, 1.49, 2.0
# published ALEPH means (Table 53) for validation: energy -> (mean, stat, sys)
PUB_T = {91.2: (0.0661, 0.0001, 0.0016), 133.0: (0.0654, 0.0025, 0.0034), 161.0: (0.0618, 0.0037, 0.0034),
         172.0: (0.0564, 0.0039, 0.0034), 183.0: (0.0575, 0.0018, 0.0034), 189.0: (0.0556, 0.0012, 0.0029),
         196.0: (0.0568, 0.0021, 0.0036), 200.0: (0.0467, 0.0012, 0.0020), 206.0: (0.0562, 0.0013, 0.0050)}
PUB_C = {91.2: (0.2623, 0.0004, 0.0057), 133.0: (0.2519, 0.0076, 0.0098), 161.0: (0.2415, 0.0120, 0.0098),
         172.0: (0.2208, 0.0122, 0.0098), 183.0: (0.2264, 0.0058, 0.0098), 189.0: (0.2235, 0.0039, 0.0098),
         196.0: (0.2231, 0.0063, 0.0087), 200.0: (0.1940, 0.0044, 0.0075), 206.0: (0.2218, 0.0042, 0.0139)}

checks = []
def check(tag, ok, msg=""):
    checks.append((tag, bool(ok), msg))
    print(f"{tag} {'PASS' if ok else 'FAIL'} {msg}")


def load(n):
    lines = open(os.path.join(RAW, f"t{n}.csv")).read().splitlines()
    hi, rows = None, []
    for l in lines:
        if l.startswith("#") or not l.strip():
            continue
        if hi is None:
            hi = [c.strip() for c in l.split(",")]; continue
        p = [x.strip() for x in l.split(",")]
        if len(p) == len(hi):
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                pass
    return hi, np.array(rows)


def moment1(n, obs):
    hi, a = load(n)
    x = a[:, 0].copy(); lo = a[:, 1]; hiE = a[:, 2]; val = a[:, 3]; w = hiE - lo
    if obs == "tau" and n == 54:           # table 54 is THRUST, convert to 1-T
        x = 1.0 - x
    norm = float(np.sum(val * w))
    stat = float(np.sqrt(np.sum((w * a[:, 4] * x) ** 2)))
    vsys = 0.0
    for j in range(6, a.shape[1] - 1, 2):
        vsys += float(np.sum(w * a[:, j] * x)) ** 2
    m = float(np.sum(val * w * x) / norm)
    return m, stat / norm, np.sqrt(vsys) / norm, norm


def alpha_at(Q, asMZ):
    def rhs(t, a):
        return [-B0 * a[0] ** 2 - B1 * a[0] ** 3]
    s = solve_ivp(rhs, [0.0, np.log(Q * Q / (MZ * MZ))], [asMZ / (4 * np.pi)], rtol=1e-11, atol=1e-15)
    return float(4 * np.pi * s.y[0, -1])


def pred(asMZ, a0, Q, which):
    al = alpha_at(Q, asMZ); x = al / (2 * np.pi)
    A, B, C = COEF[which]
    pert = A * x + B * x * x + C * x ** 3
    P = 4.0 * (4.0 / 3.0) / np.pi ** 2 * M_DISP * (MU_I / Q) * (a0 - (al + K_CMW * al * al / (2 * np.pi)))
    return float(pert + AO[which] * P)


def main():
    tdat, cdat = [], []
    for n, E in TAB_T.items():
        m, es, ey, nm = moment1(n, "tau"); tdat.append((E, m, es, ey, nm))
    for n, E in TAB_C.items():
        m, es, ey, nm = moment1(n, "C"); cdat.append((E, m, es, ey, nm))
    tdat.sort(); cdat.sort()
    check("C66", all(abs(r[4] - 1.0) < 0.02 for r in tdat + cdat)
          and abs(tdat[0][1] - PUB_T[91.2][0]) < 0.0004 and abs(cdat[0][1] - PUB_C[91.2][0]) < 0.001,
          "raw moments normalized (<2% tail) and reproduce Table 53 at 91.2 GeV")
    # validation against published means (within 2 sigma of combined error)
    pulls = []
    for r in tdat:
        pub = PUB_T[r[0]]
        pulls.append((r[1] - pub[0]) / np.hypot(pub[1], pub[2]))
    for r in cdat:
        pub = PUB_C[r[0]]
        pulls.append((r[1] - pub[0]) / np.hypot(pub[1], pub[2]))
    check("C67", max(abs(p) for p in pulls) < 2.0, f"max |data - Table53|/sigma = {max(abs(p) for p in pulls):.2f}")

    y = np.array([r[1] for r in tdat] + [r[1] for r in cdat])
    err = np.array([np.hypot(r[2], r[3]) for r in tdat] + [np.hypot(r[2], r[3]) for r in cdat])

    def model(p):
        return np.array([pred(p[0], p[1], E, w) for w, dat in (("tau", tdat), ("C", cdat)) for E, *_ in dat])

    def resid(p):
        return (model(p) - y) / err

    r = least_squares(resid, [0.118, 0.4], bounds=([0.09, 0.0], [0.15, 2.0]))
    chi2 = float(np.sum(r.fun ** 2)); dof = len(y) - 2
    cov = np.linalg.inv(r.jac.T @ r.jac) * (chi2 / dof)
    as_val, a0_val = float(r.x[0]), float(r.x[1])
    as_err, a0_err = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    param_corr = float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    check("C68", 0.09 < as_val < 0.15 and chi2 / dof < 2.0,
          f"alpha_s={as_val:.5f}+-{as_err:.5f}, chi2/dof={chi2:.2f}/{dof}, corr(alpha_s,alpha_0)={param_corr:.2f}")

    # leave-one-energy-out stability (both observables at a given energy removed)
    loo = []
    for k in range(8):
        mask = np.ones(16, dtype=bool); mask[k] = False; mask[k + 8] = False
        rk = least_squares(lambda p: ((model(p) - y) / err)[mask], [0.118, 0.4], bounds=([0.09, 0.0], [0.15, 2.0]))
        loo.append({"energy": float(tdat[k][0]), "alpha_s": float(rk.x[0]), "alpha0": float(rk.x[1]),
                    "chi2": float(np.sum(rk.fun ** 2))})

    # correlation extremes: systematics fully correlated across energies within an observable
    V = np.zeros((16, 16))
    for b in (0, 8):
        s = np.array([r[3] for r in tdat] if b == 0 else [r[3] for r in cdat])
        V[b:b + 8, b:b + 8] = np.outer(s, s)
    Ccor = V + np.diag(err ** 2 - np.array([r[3] ** 2 for r in tdat] + [r[3] ** 2 for r in cdat]))
    Lc = np.linalg.cholesky(Ccor)
    rc = least_squares(lambda p: np.linalg.solve(Lc, model(p) - y), [0.118, 0.4], bounds=([0.09, 0.0], [0.15, 2.0]))
    chi2_c = float(np.sum(rc.fun ** 2))
    check("C69", r.x[0] - 0.02 < rc.x[0] < r.x[0] + 0.02,
          f"fully correlated systematics shift alpha_s to {rc.x[0]:.5f} (chi2={chi2_c:.1f}/14)")

    world, werr = 0.1180, 0.0009
    tension = (as_val - world) / np.hypot(as_err, werr)
    check("C70", abs(tension) < 2.0, f"alpha_s(M_Z) agrees with PDG 2026 world average ({world}+-{werr}) at {tension:.2f} sigma (including fit error)")

    out = {
        "data": {"source": "HEPData 12794 (ALEPH), Tables 54-61, 86-93", "energies": E8,
                 "tau": [[round(x, 6) for x in r] for r in tdat],
                 "C": [[round(x, 6) for x in r] for r in cdat]},
        "fit": {"alpha_s_MZ": as_val, "alpha_s_err": as_err, "alpha0_2GeV": a0_val,
                "alpha0_err": a0_err, "chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof,
                "n_points": len(y), "world_average": [world, werr], "tension_sigma": tension},
        "param_corr": param_corr,
        "loo": loo,
        "correlation_extreme": {"alpha_s_MZ": float(rc.x[0]), "alpha0": float(rc.x[1]), "chi2": chi2_c},
        "validation_pulls": [round(float(p), 3) for p in pulls],
        "checks": [{"id": t, "pass": ok, "msg": m} for t, ok, m in checks],
        "all_pass": all(ok for _, ok, _ in checks),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    # supplemental table S9
    rows = []
    for i, E in enumerate(E8):
        mt, est, eyt = tdat[i][1], tdat[i][2], tdat[i][3]
        mc, esc, eyc = cdat[i][1], cdat[i][2], cdat[i][3]
        pt = pred(as_val, a0_val, E, "tau"); pc = pred(as_val, a0_val, E, "C")
        rows.append(f"{E:.1f} & {mt:.4f}$\\pm${est:.4f}$\\pm${eyt:.4f} & {pt:.4f} & "
                    f"{mc:.4f}$\\pm${esc:.4f}$\\pm${eyc:.4f} & {pc:.4f}\\\\")
    tex = ("\\begingroup\\scriptsize\\renewcommand{\\arraystretch}{0.95}\n"
           "\\begin{longtable}{@{}ccccc@{}}\n"
           "\\caption{Direct cross-check from raw event-shape data (Sec.~\\ref{sec:rawfit}). ALEPH event-shape means $\\langle\\tau\\rangle=\\langle 1-T\\rangle$ "
           "and $\\langle C\\rangle$ extracted directly from the normalized HEPData distributions (Tables~54--61 and 86--93 of "
           "Ref.~\\cite{HEPData12794}), with statistical and systematic uncertainties propagated from the bins, compared with the "
           "NNLO$+$dispersive model at the best-fit point $\\alpha_s(M_Z)=%.5f\\pm%.5f$ (fit error only), $\\alpha_0(2\\,\\mathrm{GeV})=%.2f\\pm%.2f$ "
           "$(\\chi^2/\\mathrm{dof}=%.1f/%d)$.}\\\\label{tab:S9}\\\\\n"
           "\\toprule\n$\\sqrt{s}$ [GeV] & $\\langle\\tau\\rangle$ data & model & $\\langle C\\rangle$ data & model\\\\\n\\midrule\n"
           "\\endfirsthead\n\\toprule\n$\\sqrt{s}$ [GeV] & $\\langle\\tau\\rangle$ data & model & $\\langle C\\rangle$ data & model\\\\\n\\midrule\\endhead\n"
           "\\bottomrule\\endlastfoot\n" % (as_val, as_err, a0_val, a0_err, chi2, dof)
           + "\n".join(rows) + "\n\\end{longtable}\\endgroup\n")
    tex = tex.replace("}" + chr(92)*2 + "label{tab:S9}", chr(92) + "label{tab:S9}}")
    open(TAB, "w").write(tex)
    print(f"wrote {os.path.relpath(OUT, ROOT)} and {os.path.relpath(TAB, ROOT)}")
    if not out["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

