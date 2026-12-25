#!/usr/bin/env python3
"""
theory_covariance.py -- hierarchical ("theory covariance") calibration of the
frame-aligned combination of the PDG 2024 alpha_s(M_Z) determinations.

Model (Sec. II G of paper_prd.tex).  For the 35 non-lattice entries, with
family f(i) in {tau, QQbar, PDF, jets, hadron, EW}:

    a_i = alpha + u_{f(i)} + eps_i,   eps_i ~ N(0, sigma_i^2),
    u_f ~ N(0, tau_f^2),               tau_f ~ p_f(tau)  (half-normal, scale b_f)

and a flat prior on alpha.  The quoted errors sigma_i are the published ones
(kappa = 1 in the primary model; a global scaling kappa is varied in the
sensitivity block).

The half-range s_c is the plug-in value of tau_f; here tau_f is a parameter
with a theory-motivated prior, and the posterior of the BLUE floor

    sigma_floor(tau) = ( sum_f 1/tau_f^2 )^(-1/2)

is reported.  Because C_f(tau) = diag(sigma^2) + tau^2 1 1^T is a rank-one
update of a diagonal matrix, the family likelihood is analytic (Sherman--
Morrison and the matrix determinant lemma):

    log det C = sum_i log sigma_i^2 + log(1 + tau^2 S),      S = sum_i 1/sigma_i^2
    r^T C^-1 r = sum_i r_i^2/sigma_i^2
                 - tau^2 (sum_i r_i/sigma_i^2)^2 / (1 + tau^2 S),   r = a - alpha 1.

For fixed alpha the six families are independent, so
    p(alpha | data) proportional to prod_f int dtau N(a_f | alpha 1, C_f(tau)) p_f(tau),
a one-dimensional integral evaluated on a uniform tau grid; tau_f | alpha is
sampled from the same one-dimensional conditional.  alpha, tau_f are drawn
exactly (i.i.d., no MCMC) from the discretized posterior.

Priors (absolute units of alpha_s):
  theory-anchored (primary): b_tau = 0.0015  (1.3% FOPT-CIPT shift at M_Z,
      Pich 2016), b_jets = 0.011 (9.3% thrust same-data envelope, Abbate 2011),
      b = 0.005 for QQbar, PDF, hadron, EW (weakly informative: comparable to
      the tabulated half-ranges 0.0013-0.0026 and below the same-data envelopes).
  sensitivity: half-normal b = 0.002, 0.005, 0.010; exponential with mean s_c;
      half-normal with median s_c; log-uniform [1e-4, 0.03]; global quoted-error
      scale kappa = 0.6, 0.8 (fixed) and kappa free with a log-uniform prior.

Lattice: one entry; for the all-36 variant its shared scale is fixed to the
FLAG sub-class half-range tau_lat = 0.000445 and the floor includes 1/tau_lat^2.

Outputs: outputs/theory_covariance_results.json
Checks:  C42-C49 (assertions; exit code != 0 on failure).
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
OUT = os.path.join(ROOT, "outputs", "theory_covariance_results.json")

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW"]
TAU_LAT = 0.000445          # FLAG 2021 sub-class half-range (see verify_frame_average.py)
SEED = 20261223
NSAMP = 50000
TMAX = 0.03                 # tau grid upper edge (25% of alpha_s)
LU_MIN = 1e-4               # lower edge of the log-uniform prior variant
NT = 3001
ALPHA_LO, ALPHA_HI, NA = 0.1140, 0.1215, 401

# primary (theory-anchored) half-normal scales
B_ANCHOR = {"tau": 0.0015, "jets": 0.011, "QQbar": 0.005, "PDF": 0.005,
            "hadron": 0.005, "EW": 0.005}


def load():
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            r["value"] = float(r["value"]); r["err"] = float(r["err"])
            rows.append(r)
    fam = {c: [r for r in rows if r["category"] == c] for c in CATS}
    data = {c: (np.array([r["value"] for r in fam[c]]), np.array([r["err"] for r in fam[c]]))
            for c in CATS}
    lat = [r for r in rows if r["category"] == "lattice"][0]
    return data, (lat["value"], lat["err"])


def half_range(v):
    v = np.asarray(v, float)
    return round((v.max() - v.min()) / 2.0, 6)


def loglik(a, sig, alphas, taus, kappa=1.0):
    """log N(a | alpha 1, diag((kappa sig)^2) + tau^2 1 1^T); shape (A, T)."""
    s = (kappa * sig) ** 2
    w = 1.0 / s
    S = w.sum()
    r = a[None, :] - np.asarray(alphas)[:, None]                 # (A, n)
    chi0 = (r ** 2 * w).sum(1)                                   # (A,)
    sumr = (r * w).sum(1)                                        # (A,)
    tau = np.asarray(taus)[None, :]                              # (1, T)
    den = 1.0 + tau ** 2 * S
    ld = np.log(s).sum() + np.log(den)                           # (1, T)
    chi = chi0[:, None] - tau ** 2 * (sumr[:, None] ** 2) / den  # (A, T)
    return -0.5 * (ld + chi + len(a) * np.log(2 * np.pi))


def loglik_direct(a, sig, alpha, tau, kappa=1.0):
    """Reference implementation with explicit matrices (used in check C42)."""
    s = (kappa * np.asarray(sig)) ** 2
    C = np.diag(s) + tau ** 2 * np.ones((len(a), len(a)))
    sign, ld = np.linalg.slogdet(C)
    r = np.asarray(a) - alpha
    return -0.5 * (ld + r @ np.linalg.solve(C, r) + len(a) * np.log(2 * np.pi))


def log_prior(tau, b, kind="hn"):
    tau = np.asarray(tau, float)
    if kind == "hn":                      # half-normal, scale b
        return np.log(2.0 / np.sqrt(2 * np.pi) / b) - tau ** 2 / (2 * b ** 2)
    if kind == "exp":                     # exponential, mean b
        return -tau / b - np.log(b)
    if kind == "lu":                      # log-uniform on [LU_MIN, TMAX], 0 below
        return np.where(tau >= LU_MIN, -np.log(np.maximum(tau, LU_MIN)), -np.inf)
    raise ValueError(kind)


def hn(bmap):
    return dict(bmap, _kind="hn")


def exp(bmap):
    return dict(bmap, _kind="exp")


def lu(bmap):
    return dict({c: 1.0 for c in CATS}, _kind="lu")


def log_marg_alpha(data, alphas, taus, prior, kappa=1.0, include_lattice=None):
    """log [ prod_f int dtau N(a_f|alpha,C_f) p_f(tau) ] x lattice factor (optional)."""
    A = len(alphas); T = len(taus)
    L = np.zeros(A)
    for c in CATS:
        a, sig = data[c]
        m = loglik(a, sig, alphas, taus, kappa) + log_prior(taus, prior[c], prior["_kind"])[None, :]
        mx = m.max(1)
        L += mx + np.log(np.trapz(np.exp(m - mx[:, None]), taus, axis=1))
    if include_lattice is not None:
        aL, sL = include_lattice
        L += -0.5 * ((aL - alphas) ** 2 / (sL ** 2 + TAU_LAT ** 2)
                     + np.log(2 * np.pi * (sL ** 2 + TAU_LAT ** 2)))
    return L


def sample(prior, N=NSAMP, seed=SEED, kappa=1.0, include_lattice=None,
           NT_=NT, NA_=NA, TMAX_=TMAX):
    """i.i.d. draws of (alpha, tau_1..tau_6, floor) from the discretized posterior."""
    rng = np.random.default_rng(seed)
    taus = np.linspace(0.0, TMAX_, NT_)
    alphas = np.linspace(ALPHA_LO, ALPHA_HI, NA_)
    L = log_marg_alpha(data, alphas, taus, prior, kappa, include_lattice)
    w = np.exp(L - L.max())
    w /= np.trapz(w, alphas)
    # posterior mass at the alpha grid edges (must be negligible)
    edge = max(w[0], w[-1]) / w.max()
    cdf = np.cumsum(w); cdf /= cdf[-1]
    ial = np.searchsorted(cdf, rng.random(N)).clip(0, NA_ - 1)
    al = alphas[ial]
    ts = {}
    inv = np.zeros(N)
    for c in CATS:
        a, sig = data[c]
        m = loglik(a, sig, alphas, taus, kappa) + log_prior(taus, prior[c], prior["_kind"])[None, :]
        m -= m.max(1, keepdims=True)
        ww = np.exp(m)
        cw = np.cumsum(ww, axis=1); cw /= cw[:, -1:]
        out = np.empty(N)
        for i in np.unique(ial):
            sel = ial == i
            k = sel.sum()
            out[sel] = taus[np.searchsorted(cw[i], rng.random(k)).clip(0, NT_ - 1)]
        ts[c] = out
        inv += 1.0 / np.maximum(out, 1e-9) ** 2
    floor = 1.0 / np.sqrt(inv)
    if include_lattice is not None:
        floor = 1.0 / np.sqrt(inv + 1.0 / TAU_LAT ** 2)
    return dict(al=al, ts=ts, floor=floor, edge=edge)


def q(x, p):
    return float(np.percentile(x, p))


def summary(fl, target=0.000118, plug=None):
    d = dict(median=q(fl, 50), q16=q(fl, 16), q84=q(fl, 84), q025=q(fl, 2.5), q975=q(fl, 97.5),
             mean=float(fl.mean()),
             p_gt_target=float((fl > target).mean()))
    if plug is not None:
        d["pct_of_plug"] = float((fl < plug).mean() * 100.0)
    return d


def profile_upper(a, sig, kind="95"):
    """Likelihood-only upper limit on tau (alpha profiled); returns tau_95 and alpha_hat."""
    w = 1.0 / sig ** 2; S = w.sum()
    al = float((w * a).sum() / S)
    r = a - al
    def two_dll(tau):
        s = sig ** 2
        C = np.diag(s) + tau ** 2 * np.ones((len(a), len(a)))
        _, ld = np.linalg.slogdet(C)
        q = r @ np.linalg.solve(C, r)
        C0 = np.diag(s); _, ld0 = np.linalg.slogdet(C0); q0 = (r ** 2 / s).sum()
        return (ld + q) - (ld0 + q0)
    grid = np.linspace(0.0, 0.03, 6001)
    v = np.array([two_dll(t) for t in grid])
    idx = np.where(v > 3.841)[0]
    return (float(grid[idx[0]]) if len(idx) else float("nan")), al, float(r @ np.linalg.solve(np.diag(sig**2), r))


def main():
    global data
    data, lat = load()
    res = {"checks": {}, "grid": dict(NT=NT, NA=NA, TMAX=TMAX, N=NSAMP, seed=SEED)}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        res["checks"][cid] = {"name": name, "pass": bool(cond), "detail": detail}
        print(("PASS" if cond else "FAIL"), cid, name, "|", detail)
        ok = ok and bool(cond)

    b_anch = dict(B_ANCHOR)
    b_flat = {c: 0.005 for c in CATS}
    sc = {c: half_range(data[c][0]) for c in CATS}

    # ---- C42: Sherman-Morrison likelihood equals direct Gaussian -----------
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(200):
        c = CATS[rng.integers(len(CATS))]
        a, sig = data[c]
        al = rng.uniform(0.116, 0.120)
        tau = rng.uniform(1e-5, 0.02)
        kap = rng.uniform(0.5, 1.2)
        v1 = float(loglik(a, sig, [al], [tau], kap)[0, 0])
        v2 = loglik_direct(a, sig, al, tau, kap)
        worst = max(worst, abs(v1 - v2))
    check("C42", "Sherman-Morrison likelihood equals explicit Gaussian matrix",
          worst < 1e-8, f"max |dloglik| = {worst:.1e} over 200 random (family, alpha, tau, kappa)")

    # ---- C43: floor identity for the block covariance ----------------------
    worst = 0.0
    rng2 = np.random.default_rng(8)
    for _ in range(200):
        tv = {c: rng2.uniform(2e-4, 0.006) for c in CATS}
        # explicit BLUE floor with C_frame = block(tau_c^2 1 1^T) and sigma -> 0
        rows = []
        for c in CATS:
            a, sig = data[c]
            for i in range(len(a)):
                rows.append((c, a[i]))
        n = len(rows)
        Cf = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if rows[i][0] == rows[j][0]:
                    Cf[i, j] = tv[rows[i][0]] ** 2
        one = np.ones(n)
        explicit = float(1.0 / np.sqrt(one @ np.linalg.pinv(Cf) @ one))
        closed = float(1.0 / np.sqrt(sum(1.0 / tv[c] ** 2 for c in CATS)))
        worst = max(worst, abs(explicit - closed) / closed)
    check("C43", "BLUE floor of the block covariance equals (sum_c 1/tau_c^2)^(-1/2)",
          worst < 1e-6, f"max relative deviation = {worst:.1e} over 200 random tau vectors")

    # ---- primary posterior (theory-anchored priors) ------------------------
    pri = hn(b_anch)
    s_prim = sample(pri)
    fl = s_prim["floor"]
    plug_nl = float((1.0 / np.sqrt(sum(1.0 / sc[c] ** 2 for c in CATS))))
    prim = summary(fl, target=0.000118, plug=plug_nl)
    prim["p_gt_0.31"] = float((fl > 0.000367).mean())
    prim["p_gt_0.55"] = float((fl > 0.000648).mean())
    prim["alpha_mean"] = float(s_prim["al"].mean()); prim["alpha_sd"] = float(s_prim["al"].std())
    prim["alpha_q16"] = q(s_prim["al"], 16); prim["alpha_q84"] = q(s_prim["al"], 84)
    prim["alpha_median"] = q(s_prim["al"], 50)
    prim["floor_plug_nonlattice"] = plug_nl
    prim["floor_plug_all"] = float(1.0 / np.sqrt(sum(1.0 / sc[c] ** 2 for c in CATS) + 1.0 / TAU_LAT ** 2))
    prim["edge_mass"] = float(s_prim["edge"])
    prim["tau"] = {c: dict(median=q(s_prim["ts"][c], 50), q16=q(s_prim["ts"][c], 16),
                           q84=q(s_prim["ts"][c], 84), q025=q(s_prim["ts"][c], 2.5),
                           q975=q(s_prim["ts"][c], 97.5), q95=q(s_prim["ts"][c], 95),
                           half_range=sc[c]) for c in CATS}
    res["primary"] = prim
    print("primary: floor median %.5f (%.3f%%), 68%% [%.5f, %.5f], 95%% upper %.5f; "
          "alpha %.5f +- %.5f; P(>0.1%%) %.2f; pct of plug %.0f" %
          (prim["median"], 100 * prim["median"] / 0.1178, prim["q16"], prim["q84"], prim["q975"],
           prim["alpha_mean"], prim["alpha_sd"], prim["p_gt_target"], prim["pct_of_plug"]))

    # ---- all-36 variant (lattice tau fixed to 0.000445) --------------------
    s_all = sample(pri, include_lattice=lat)
    fa = summary(s_all["floor"], target=0.000118, plug=prim["floor_plug_all"])
    fa["p_gt_0.31"] = float((s_all["floor"] > 0.000367).mean())
    fa["alpha_mean"] = float(s_all["al"].mean()); fa["alpha_sd"] = float(s_all["al"].std())
    res["all36"] = fa

    # ---- C44: quadrature / sampling convergence -----------------------------
    s_co = sample(pri, N=20000, seed=SEED + 1, NT_=1501, NA_=151, TMAX_=0.03)
    s_s2 = sample(pri, N=20000, seed=SEED + 2)
    d_med = abs(q(s_co["floor"], 50) - prim["median"])
    d_q95 = abs(q(s_co["floor"], 97.5) - prim["q975"])
    d_seed = abs(q(s_s2["floor"], 50) - q(fl[:20000], 50))
    check("C44", "quadrature and sampling convergence",
          d_med < 1.5e-5 and d_q95 < 6e-5 and d_seed < 1.2e-5 and prim["edge_mass"] < 1e-3,
          f"|d median| coarse grid {d_med:.1e}, |d 97.5%| {d_q95:.1e}, seed diff {d_seed:.1e}, "
          f"alpha edge mass {prim['edge_mass']:.1e}")

    # ---- C45: data-only limits exceed the half-ranges; plug-in is upper-end -
    lim = {}
    for c in CATS:
        a, sig = data[c]
        t95, al, q0 = profile_upper(a, sig)
        lim[c] = dict(tau95=t95, half_range=sc[c], ratio=t95 / sc[c], q=round(q0, 3))
    all_above = all(lim[c]["tau95"] > 1.8 * lim[c]["half_range"] for c in CATS)
    check("C45", "data-only 95% CL limits on tau_f exceed the half-ranges; plug-in at upper end",
          all_above and 0.80 < prim["pct_of_plug"] / 100 < 0.95 and 0.65 < prim["p_gt_target"] < 0.85,
          f"tau95/s_c = " + ", ".join("%s %.1f" % (c, lim[c]["ratio"]) for c in CATS) +
          f"; plug-in at {prim['pct_of_plug']:.0f}th pct; P(floor>0.1%)={prim['p_gt_target']:.2f}")
    res["data_limits"] = lim

    # ---- C58: data-only ceiling on the floor from the six 95% CL limits -----
    inv = sum(1.0 / lim[c]["tau95"] ** 2 for c in CATS)
    floor_ceiling = inv ** -0.5
    res["data_ceiling"] = dict(floor_ceiling=floor_ceiling, target=0.000118,
                               ratio_to_target=floor_ceiling / 0.000118,
                               frac=floor_ceiling / 0.118)
    check("C58", "data-only ceiling on the floor (six 95% CL limits inserted into Eq. (floor)) is between 0.118e-3 and 3e-3",
          0.000118 < floor_ceiling < 0.003,
          f"floor < {floor_ceiling*1e3:.2f}e-3 ({floor_ceiling/0.118*100:.2f}%) = "
          f"{floor_ceiling/0.000118:.1f} x the 0.1% target")

    # ---- C46: prior and quoted-error-scale sensitivity ----------------------
    sens = {}
    for b in (0.002, 0.005, 0.010):
        s = sample(hn({c: b for c in CATS}), N=20000)
        sens["hn_b_%.3f" % b] = summary(s["floor"], plug=plug_nl)
    s = sample(hn({c: sc[c] / 0.6745 for c in CATS}), N=20000)
    sens["hn_median_sc"] = summary(s["floor"], plug=plug_nl)
    s = sample(hn(b_anch), N=20000, kappa=0.6)
    sens["kappa_0.6"] = summary(s["floor"], plug=plug_nl)
    s = sample(hn(b_anch), N=20000, kappa=0.8)
    sens["kappa_0.8"] = summary(s["floor"], plug=plug_nl)
    s = sample(lu(None), N=20000)
    sens["log_uniform"] = summary(s["floor"], plug=plug_nl)
    s = sample(exp(b_anch), N=20000)
    sens["exp_anchored"] = summary(s["floor"], plug=plug_nl)

    med = {k: v["median"] for k, v in sens.items()}
    up = {k: v["q975"] for k, v in sens.items()}
    cond_c46 = (med["hn_b_0.002"] < med["hn_b_0.005"] < med["hn_b_0.010"]
                and abs(med["kappa_0.6"] - prim["median"]) / prim["median"] < 0.05
                and abs(med["kappa_0.8"] - prim["median"]) / prim["median"] < 0.05
                and med["log_uniform"] < prim["median"]
                and prim["q975"] < 0.0012)
    check("C46", "prior sensitivity is monotone and documented; kappa scaling leaves the floor unchanged",
          cond_c46,
          f"median floor (x1e-3): HN b=0.002 {med['hn_b_0.002']*1e3:.3f}, 0.005 {med['hn_b_0.005']*1e3:.3f}, "
          f"0.010 {med['hn_b_0.010']*1e3:.3f}; median-s_c {med['hn_median_sc']*1e3:.3f}; "
          f"kappa 0.6/0.8 {med['kappa_0.6']*1e3:.3f}/{med['kappa_0.8']*1e3:.3f}; "
          f"log-uniform {med['log_uniform']*1e3:.3f}; 95% upper (primary) {prim['q975']*1e3:.3f}")
    res["sensitivity"] = sens

    # ---- C47: free quoted-error scale (log-uniform 0.3-1.5) -----------------
    kap_grid = np.linspace(0.30, 1.50, 41)
    al_grid = np.linspace(ALPHA_LO, ALPHA_HI, 161)
    taus = np.linspace(0.0, TMAX, 1501)
    LP = np.zeros((len(kap_grid), len(al_grid)))
    for ik, kap in enumerate(kap_grid):
        LP[ik] = log_marg_alpha(data, al_grid, taus, pri, kappa=kap) - np.log(kap)
    W = np.exp(LP - LP.max())
    # sample (kappa, alpha) from the grid, then tau_f | kappa, alpha
    rng3 = np.random.default_rng(SEED + 5)
    N3 = 30000
    cw = np.cumsum(W.ravel()); cw /= cw[-1]
    idx = np.searchsorted(cw, rng3.random(N3)).clip(0, W.size - 1)
    ik, ia = np.unravel_index(idx, W.shape)
    kap_s = kap_grid[ik]; al_s = al_grid[ia]
    inv = np.zeros(N3)
    for c in CATS:
        a, sig = data[c]
        out = np.empty(N3)
        # conditional weights on the tau grid for every (kappa, alpha) grid row used
        for k in np.unique(ik):
            rows = np.where(ik == k)[0]
            for i in np.unique(ia[rows]):
                sel = rows[ia[rows] == i]
                m = loglik(a, sig, [al_grid[i]], taus, kappa=kap_grid[k])[0] + log_prior(taus, pri[c], "hn")
                m -= m.max(); ww = np.exp(m); cw2 = np.cumsum(ww); cw2 /= cw2[-1]
                out[sel] = taus[np.searchsorted(cw2, rng3.random(len(sel))).clip(0, len(taus) - 1)]
        inv += 1.0 / np.maximum(out, 1e-9) ** 2
    fl_k = 1.0 / np.sqrt(inv)
    kfree = dict(kappa_median=float(np.median(kap_s)), kappa_q16=float(np.percentile(kap_s, 16)),
                 kappa_q84=float(np.percentile(kap_s, 84)),
                 floor_median=q(fl_k, 50), floor_q16=q(fl_k, 16), floor_q84=q(fl_k, 84),
                 floor_q975=q(fl_k, 97.5), p_gt_target=float((fl_k > 0.000118).mean()),
                 alpha_mean=float(al_s.mean()), alpha_sd=float(al_s.std()))
    res["kappa_free"] = kfree
    check("C47", "free quoted-error scale: kappa < 1 preferred and floor posterior moves down",
          0.55 < kfree["kappa_median"] < 0.70 and kfree["floor_median"] < prim["median"]
          and kfree["p_gt_target"] < prim["p_gt_target"],
          f"kappa {kfree['kappa_median']:.3f} [{kfree['kappa_q16']:.3f},{kfree['kappa_q84']:.3f}]; "
          f"floor median {kfree['floor_median']*1e3:.3f}e-3 (95% <= {kfree['floor_q975']*1e3:.3f}e-3); "
          f"P(>0.1%) {kfree['p_gt_target']:.2f}")

    # ---- C48: alpha posterior consistent with the plug-in combination -------
    c48 = abs(prim["alpha_mean"] - 0.11783) < 3 * prim["alpha_sd"]
    check("C48", "hierarchical alpha posterior consistent with the frame-aligned plug-in value",
          c48 and abs(prim["alpha_mean"] - 0.11783) < 5e-4,
          f"alpha = {prim['alpha_mean']:.5f} +- {prim['alpha_sd']:.5f} vs 0.11783 +- 0.00078 "
          f"(pull {(prim['alpha_mean'] - 0.11783) / prim['alpha_sd']:.2f} sigma)")

    # ---- C49: cross-family common systematic quadrature ----------------------
    qg = {sg: dict(median=q(np.sqrt(fl ** 2 + sg ** 2), 50), q16=q(np.sqrt(fl ** 2 + sg ** 2), 16),
                   q84=q(np.sqrt(fl ** 2 + sg ** 2), 84), q975=q(np.sqrt(fl ** 2 + sg ** 2), 97.5))
          for sg in (0.0005, 0.0010)}
    res["global_systematic_quadrature"] = qg
    check("C49", "adding a common cross-family scale raises the floor by quadrature",
          qg[0.0005]["median"] > prim["median"] and qg[0.0010]["median"] > qg[0.0005]["median"],
          f"median floor: {prim['median']*1e3:.3f} -> {qg[0.0005]['median']*1e3:.3f} (s_g=0.0005) "
          f"-> {qg[0.0010]['median']*1e3:.3f} (s_g=0.001)")

    res["all_pass"] = ok
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", os.path.relpath(OUT, ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())