#!/usr/bin/env python3
"""
pdg2026_replication.py -- out-of-sample edition test of the frame analysis on
the PDG 2026 Review (QCD review, Sec. 9.4, rpp2026-rev-qcd.pdf, 1 June 2026).

Protocol (frozen from the 2024 analysis, nothing refitted):
  * inputs: the determinations that enter the PDG 2026 Table 9.1 pre-averages
    (37 entries: 5 tau, 6 QQbar, 7 PDF, 7 jets, 10 hadron, 1 EW, 1 lattice);
  * frame coding: the same binary rubric (v1.1) applied to the 2026 Review text;
  * estimator: the same half-range covariance C_ij = delta_ij sigma_i^2 +
    1[c_i=c_j] s_c^2 (lattice: s_c = half-range of the FLAG 2024 sub-classes);
  * hierarchical model: a_i = alpha + u_f + eps_i with the same theory-anchored
    half-normal priors (b_tau = 0.0015, b_jets = 0.011, b = 0.005 otherwise);
    the EW family has a single entry in 2026 and enters with tau_EW = 0.

Outputs: outputs/pdg2026_results.json
Checks:  C59-C65 (assertions; exit code != 0 on failure).
"""
import csv, json, os, sys
import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2026_alpha_s_entries.csv")
CENSUS = os.path.join(ROOT, "data", "frame_census_coding_2026.csv")
OUT = os.path.join(ROOT, "outputs", "pdg2026_results.json")

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
MULTI = ["tau", "QQbar", "PDF", "jets", "hadron"]     # families with n >= 2 in 2026
B = {"tau": 0.0015, "jets": 0.011, "QQbar": 0.005, "PDF": 0.005, "hadron": 0.005}
SEED = 20261223
NSAMP = 50000
ALPHA_LO, ALPHA_HI, NA = 0.1140, 0.1215, 401
TMAX, NT = 0.03, 3001
TARGET = 0.000118                     # 0.1% of alpha_s = 0.118

# PDG 2026 Table 9.1 (unweighted pre-averages; value, mean quoted error)
PDG_PRE = {"tau": (0.1171, 0.0017), "QQbar": (0.1181, 0.0037), "PDF": (0.1161, 0.0022),
           "jets": (0.1189, 0.0037), "hadron": (0.1170, 0.0025), "EW": (0.1221, 0.0027),
           "lattice": (0.1183, 0.0007)}
PDG_NONLAT = (0.1178, 0.0010)
PDG_WORLD = (0.1180, 0.0009)

# FLAG 2024 pre-averages ("sub-classes") as printed in PDG 2026, Sec. 9.4.7
SUBCLASS = [
    ("step scaling", 0.11848, 0.00081),
    ("decoupling", 0.11823, 0.00084),
    ("potential", 0.11782, 0.00165),
    ("light-quark vacuum polarization", 0.11863, 0.00360),
    ("Wilson loops", 0.11871, 0.00128),
    ("heavy-quark current", 0.11818, 0.00119),
]
V6 = np.array([x[1] for x in SUBCLASS])
S6 = np.array([x[2] for x in SUBCLASS])
ONE6 = np.ones(6)
RHO = 0.5


def load():
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            r["value"] = float(r["value"]); r["err"] = float(r["err"])
            rows.append(r)
    return rows


def half_range(v):
    # Identical to verify_frame_average.py (2024): round to 6 decimals so that
    # the strict coverage test sigma_i < s_c treats the boundary sigma_i == s_c
    # the same way in both editions (a rounded floating-point s_c would otherwise
    # admit entries that sit exactly on the half-range).
    v = np.asarray(v, float)
    return round(float((v.max() - v.min()) / 2.0), 6) if len(v) > 1 else 0.0


def combine(rows, spreads, scale=1.0, include_lattice=True):
    """BLUE with within-family fully correlated systematic s_c (same code path as 2024)."""
    sel = [r for r in rows if include_lattice or r["category"] != "lattice"]
    n = len(sel)
    a = np.array([r["value"] for r in sel])
    sig = np.array([r["err"] for r in sel]) * scale
    cat = [r["category"] for r in sel]
    C = np.diag(sig ** 2)
    Cf = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if cat[i] == cat[j]:
                Cf[i, j] = spreads[cat[i]] ** 2
    Ct = C + Cf
    Ci = np.linalg.pinv(Ct)
    one = np.ones(n)
    w = Ci @ one / (one @ Ci @ one)
    est = float(w @ a)
    var = float(1.0 / (one @ Ci @ one))
    vq = float(w @ C @ w); vf = float(w @ Cf @ w)
    chi2 = float((a - est) @ Ci @ (a - est))
    # closed-form floor of a block-constant covariance for families with s_c > 0
    inv2 = 0.0
    for c in CATS:
        if c == "lattice":
            if include_lattice and spreads.get("lattice", 0.0) > 0:
                inv2 += 1.0 / spreads["lattice"] ** 2
            continue
        idx = [i for i, r in enumerate(sel) if r["category"] == c]
        if len(idx) >= 2 and spreads[c] > 0:
            inv2 += 1.0 / spreads[c] ** 2
    floor_cf = 1.0 / np.sqrt(inv2) if inv2 > 0 else float("nan")
    return dict(est=est, tot=float(np.sqrt(var)), quoted=float(np.sqrt(max(vq, 0.0))),
                frame=float(np.sqrt(max(vf, 0.0))), chi2=chi2, dof=n - 1,
                n=n, floor_cf=float(floor_cf))


# ---------------- hierarchical model (same as theory_covariance.py) ----------
def loglik(a, sig, alphas, tau):
    r = a[None, :] - alphas[:, None]
    iS = 1.0 / sig ** 2
    S = iS.sum()
    ld = np.log(sig ** 2).sum() + np.log1p(tau ** 2 * S)
    quad = (r ** 2 * iS).sum(1) - tau ** 2 * (r @ iS) ** 2 / (1.0 + tau ** 2 * S)
    return -0.5 * (ld + quad)


def prior(tau, kind, b):
    if kind == "hn":
        return np.exp(-0.5 * (tau / b) ** 2)
    if kind == "hnmed":                       # half-normal with median b
        bb = b / 0.6744897501960817
        return np.exp(-0.5 * (tau / bb) ** 2)
    if kind == "exp":                         # exponential with mean b
        return np.exp(-tau / max(b, 1e-9))
    if kind == "lu":
        return np.where(tau > 1e-4, 1.0 / np.maximum(tau, 1e-12), 0.0)
    raise ValueError(kind)


def marginal_alpha(data, kind="hn", bmap=None, extra=None):
    """p(alpha | data) on a grid: prod_f int dtau N(a_f | alpha, C_f(tau)) p_f(tau),
    times the quoted-only likelihood of single-entry families (EW)."""
    AL = np.linspace(ALPHA_LO, ALPHA_HI, NA)
    TG = np.linspace(0.0, TMAX, NT)
    p = np.ones_like(AL)
    cache = {}
    for c in MULTI:
        a, sig = data[c]
        LL = np.empty((NT, NA))
        for it, t in enumerate(TG):
            LL[it] = loglik(a, sig, AL, t)
        pr = prior(TG, kind, bmap[c])
        W = LL + np.log(np.maximum(pr, 1e-300))[:, None]
        cache[c] = W
        mx = W.max(axis=0)
        p *= np.exp(mx) * np.trapz(np.exp(W - mx[None, :]), TG, axis=0)
    if extra:
        for a_i, s_i in extra:
            p *= np.exp(-0.5 * ((a_i - AL) / s_i) ** 2)
    p /= np.trapz(p, AL)
    return AL, TG, p, cache


def sample(data, kind="hn", bmap=None, N=NSAMP, seed=SEED, extra=None):
    AL, TG, p, cache = marginal_alpha(data, kind, bmap, extra)
    rng = np.random.default_rng(seed)
    cdf = np.concatenate([[0.0], np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(AL))]); cdf /= cdf[-1]
    al = np.interp(rng.random(N), cdf, AL)
    invsum = np.zeros(N)
    taus = {}
    for c in MULTI:
        W = cache[c]                                   # NT x NA
        ia = np.searchsorted(AL, al).clip(0, NA - 1)
        td = np.empty(N)
        for k in np.unique(ia):
            m = ia == k
            w = W[:, k] - W[:, k].max()
            w = np.exp(w)
            cw = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(TG))]); cw /= cw[-1]
            td[m] = np.interp(rng.random(int(m.sum())), cw, TG)
        taus[c] = td
        invsum += 1.0 / np.maximum(td, 1e-12) ** 2
    floor = 1.0 / np.sqrt(invsum)
    return al, floor, taus


def summarize(fl):
    return dict(median=float(np.median(fl)), q16=float(np.percentile(fl, 16)),
                q84=float(np.percentile(fl, 84)), q975=float(np.percentile(fl, 95)),
                mean=float(fl.mean()), p_gt_target=float((fl > TARGET).mean()),
                p_gt_plug=float((fl > 0.000763).mean()))


def profile_limits(data):
    out = {}
    for c in MULTI:
        a, sig = data[c]
        iS = 1.0 / sig ** 2
        S = iS.sum()

        def nll(t):
            C = sig ** 2 + t ** 2
            w = 1.0 / C
            al = (w * a).sum() / w.sum()
            r = a - al
            quad = (r ** 2 * iS).sum() - t ** 2 * (r @ iS) ** 2 / (1.0 + t ** 2 * S)
            ld = np.log(sig ** 2).sum() + np.log1p(t ** 2 * S)
            return 0.5 * (ld + quad)

        L0 = nll(0.0)
        lo, hi = 1e-7, 0.03
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if 2.0 * (nll(mid) - L0) < 3.841458820694124:
                lo = mid
            else:
                hi = mid
        out[c] = float(hi)
    return out


def equicorr(rows_v, rows_s, rho):
    C = (1.0 - rho) * np.diag(rows_s ** 2) + rho * np.outer(rows_s, rows_s)
    Ci = np.linalg.inv(C)
    one = np.ones(len(rows_v))
    w = Ci @ one / (one @ Ci @ one)
    return float(w @ rows_v), float(np.sqrt(w @ C @ w))


def main():
    rows = load()
    n_entries = len(rows)
    data = {c: (np.array([r["value"] for r in rows if r["category"] == c]),
                np.array([r["err"] for r in rows if r["category"] == c])) for c in CATS}
    res = {"n_entries": n_entries, "checks": {}, "subclasses": [
        dict(name=n, value=v, err=e) for n, v, e in SUBCLASS]}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        res["checks"][cid] = {"name": name, "pass": bool(cond), "detail": detail}
        print(("PASS " if cond else "FAIL ") + cid, name, "|", detail)
        ok = ok and bool(cond)

    # ---- category summary ----------------------------------------------------
    summary = {}
    spreads = {}
    for c in CATS:
        a, sig = data[c]
        if c == "lattice":
            s = half_range(V6)
        else:
            s = half_range(a)
        spreads[c] = s
        summary[c] = dict(n=int(len(a)), mean=float(a.mean()), mean_err=float(sig.mean()),
                          half_range=s, ratio=float(s / sig.mean()) if len(a) > 1 else 0.0,
                          under_covered=int(sum(1 for e in sig if round(float(e), 6) < round(float(s), 6))),
                          std=float(np.std(a, ddof=1)) if len(a) > 1 else 0.0)
    res["categories"] = summary
    res["spreads"] = spreads

    # C59: reproduce PDG 2026 Table 9.1 pre-averages from the 37 entries
    dv = max(abs(summary[c]["mean"] - PDG_PRE[c][0]) for c in CATS)
    de = max(abs(summary[c]["mean_err"] - PDG_PRE[c][1]) for c in CATS)
    check("C59", "37 entries reproduce PDG 2026 Table 9.1 pre-averages",
          dv <= 1.0e-4 and de <= 1.3e-4,
          "max |Delta mean| = %.1e, max |Delta err| = %.1e (rounding only)" % (dv, de))

    # C60: frame-aligned combinations
    all37 = combine(rows, spreads, include_lattice=True)
    nl36 = combine(rows, spreads, include_lattice=False)
    naive_all = combine(rows, {c: 0.0 for c in CATS}, include_lattice=True)
    naive_nl = combine(rows, {c: 0.0 for c in CATS}, include_lattice=False)
    res["aligned_all"] = all37; res["aligned_nonlattice"] = nl36
    res["naive_all"] = naive_all; res["naive_nonlattice"] = naive_nl
    ident = max(abs(all37["quoted"] ** 2 + all37["frame"] ** 2 - all37["tot"] ** 2),
                abs(nl36["quoted"] ** 2 + nl36["frame"] ** 2 - nl36["tot"] ** 2))
    check("C60", "frame-aligned combination (all 37; 36 non-lattice) and variance identity",
          ident < 1e-18 and abs(all37["est"] - 0.11810) < 1e-4 and abs(nl36["est"] - 0.11790) < 1e-4,
          "all %.5f+-%.5f (q %.5f + f %.5f), chi2/dof %.1f/%d; non-lattice %.5f+-%.5f (q %.5f + f %.5f), chi2/dof %.1f/%d; |q2+f2-tot2|=%.1e"
          % (all37["est"], all37["tot"], all37["quoted"], all37["frame"], all37["chi2"], all37["dof"],
             nl36["est"], nl36["tot"], nl36["quoted"], nl36["frame"], nl36["chi2"], nl36["dof"], ident))

    # C61: plug-in floor
    fl_all = combine(rows, spreads, scale=0.0, include_lattice=True)
    fl_nl = combine(rows, spreads, scale=0.0, include_lattice=False)
    pct_all = 100 * fl_all["tot"] / fl_all["est"]
    pct_nl = 100 * fl_nl["tot"] / fl_nl["est"]
    res["floor_all"] = dict(value=fl_all["tot"], percent=pct_all, est=fl_all["est"],
                            cf=fl_all["floor_cf"])
    res["floor_nonlattice"] = dict(value=fl_nl["tot"], percent=pct_nl, est=fl_nl["est"],
                                    cf=fl_nl["floor_cf"])
    check("C61", "plug-in convention floor exceeds the 0.1% target and the 2024 edition",
          pct_all > 0.31 and pct_nl > 0.55 and abs(fl_all["tot"] / fl_all["floor_cf"] - 1) < 1e-9
          and abs(fl_nl["tot"] / fl_nl["floor_cf"] - 1) < 1e-9,
          "all %.2f%% (%.3fx10^-3), non-lattice %.2f%% (%.3fx10^-3); 2024: 0.31%%, 0.55%%; closed form matches"
          % (pct_all, 1e3 * fl_all["tot"], pct_nl, 1e3 * fl_nl["tot"]))

    # C62: hierarchical posterior (5 families + EW single entry)
    extra = [(float(data["EW"][0][0]), float(data["EW"][1][0]))]
    all_al, fl, taus = sample(data, "hn", B, N=NSAMP, extra=extra)
    post = summarize(fl)
    post["alpha_mean"] = float(all_al.mean()); post["alpha_sd"] = float(all_al.std())
    post["alpha_median"] = float(np.median(all_al))
    post["alpha_q16"] = float(np.percentile(all_al, 16)); post["alpha_q84"] = float(np.percentile(all_al, 84))
    post["taus"] = {c: dict(median=float(np.median(taus[c])), q16=float(np.percentile(taus[c], 16)),
                            q84=float(np.percentile(taus[c], 84)), q975=float(np.percentile(taus[c], 95)))
                    for c in MULTI}
    res["primary"] = post

    # prior sensitivity
    sens = {}
    _, fl2, _ = sample(data, "hn", {c: 0.002 for c in MULTI}, N=20000, extra=extra)
    sens["hn_0.002"] = summarize(fl2)
    _, fl2, _ = sample(data, "hn", {c: 0.005 for c in MULTI}, N=20000, extra=extra)
    sens["hn_0.005"] = summarize(fl2)
    _, fl2, _ = sample(data, "hn", {c: 0.010 for c in MULTI}, N=20000, extra=extra)
    sens["hn_0.010"] = summarize(fl2)
    _, fl2, _ = sample(data, "hnmed", {c: spreads[c] for c in MULTI}, N=20000, extra=extra)
    sens["hn_median_sc"] = summarize(fl2)
    _, fl2, _ = sample(data, "exp", {c: spreads[c] for c in MULTI}, N=20000, extra=extra)
    sens["exponential"] = summarize(fl2)
    _, fl2, _ = sample(data, "lu", {c: 1.0 for c in MULTI}, N=20000, extra=extra)
    sens["log_uniform"] = summarize(fl2)
    res["prior_sensitivity"] = sens
    pmin = min(v["p_gt_target"] for v in sens.values()); pmax = max(v["p_gt_target"] for v in sens.values())
    medmin = min(v["median"] for v in sens.values()); medmax = max(v["median"] for v in sens.values())
    res["prior_range"] = dict(p_min=float(pmin), p_max=float(pmax),
                              med_min=float(medmin), med_max=float(medmax),
                              up_min=float(min(v["q975"] for v in sens.values())),
                              up_max=float(max(v["q975"] for v in sens.values())))
    check("C62", "hierarchical floor posterior is prior-dominated and above target",
          0.70 < post["p_gt_target"] < 0.85 and abs(post["alpha_mean"] - 0.11767) < 1e-4
          and pmin > 0.5 and medmax < 0.0006,
          "median %.2f%%, 68%% [%.2f, %.2f]%%, 95%% up %.2f%%, P(>0.1%%)=%.2f; alpha=%.5f+-%.5f; priors: median %.2f-%.2f%%, P %.2f-%.2f"
          % (100 * post["median"] / 0.1176, 100 * post["q16"] / 0.1176, 100 * post["q84"] / 0.1176,
             100 * post["q975"] / 0.1176, post["p_gt_target"], post["alpha_mean"], post["alpha_sd"],
             100 * medmin / 0.1176, 100 * medmax / 0.1176, pmin, pmax))

    # C63: data-only limits and ceiling
    lims = profile_limits(data)
    ratios = {c: lims[c] / spreads[c] for c in MULTI}
    ceiling = 1.0 / np.sqrt(sum(1.0 / lims[c] ** 2 for c in MULTI))
    res["profile_limits"] = lims; res["profile_ratios"] = ratios
    res["data_ceiling"] = dict(value=float(ceiling), percent=100 * ceiling / 0.1176,
                               ratio_target=float(ceiling / TARGET))
    check("C63", "data-only 95% CL limits give a ceiling of about 20x the target",
          all(ratios[c] > 1.0 for c in MULTI) and 1.8e-3 < ceiling < 2.8e-3,
          "limits/s_c: %.1f-%.1f; ceiling %.2fx10^-3 (%.1f%%, %.0fx target)"
          % (min(ratios.values()), max(ratios.values()), 1e3 * ceiling, 100 * ceiling / 0.1176, ceiling / TARGET))

    # C64: FLAG 2024 sub-classes and lattice treatments
    sc = half_range(V6)
    opt = minimize_scalar(lambda r: -equicorr(V6, S6, r)[1], bounds=(0.05, 0.95), method="bounded")
    rho_max, e_max = float(opt.x), float(-opt.fun)
    m5, e5 = equicorr(V6, S6, RHO)
    m0, e0 = equicorr(V6, S6, 0.0)
    lat_floor = float(np.sqrt(RHO) * (S6 ** 2).sum() / S6.sum())
    res["lattice"] = dict(half_range=sc, rho_max=rho_max, err_max=e_max, err_rho05=e5,
                          mean_rho05=m5, floor_rho05=lat_floor, mean_indep=m0, err_indep=e0)
    # all-entry posterior across four lattice treatments, using the same alpha posterior
    AL, TG, p, _ = marginal_alpha(data, "hn", B, extra)
    Treat = [("single entry, tau_lat = s_c (baseline)", sc, float(data["lattice"][0][0]), float(data["lattice"][1][0])),
             ("six sub-classes, equicorrelated (rho = 0.5)", lat_floor, m5, e5),
             ("six sub-classes, independent (rho = 0)", None, m0, e0),
             ("single entry, tau_lat = 0.0007 (frame = quoted)", 0.0007, float(data["lattice"][0][0]), float(data["lattice"][1][0]))]
    trs = []
    for name, Lam, mL, sL in Treat:
        f = fl if Lam is None else 1.0 / np.sqrt(1.0 / fl ** 2 + 1.0 / Lam ** 2)
        ww = p * np.exp(-0.5 * (mL - AL) ** 2 / sL ** 2); ww /= np.trapz(ww, AL)
        am = float(np.trapz(ww * AL, AL)); asd = float(np.sqrt(np.trapz(ww * (AL - am) ** 2, AL)))
        s = summarize(f)
        trs.append(dict(name=name, lam=(None if Lam is None else float(Lam)), lat_mean=float(mL), lat_err=float(sL),
                        floor_median=s["median"], floor_q16=s["q16"], floor_q84=s["q84"],
                        floor_q975=s["q975"], p_gt_target=s["p_gt_target"], alpha_mean=am, alpha_sd=asd))
    res["lattice_treatments"] = trs
    meds = [t["floor_median"] for t in trs]; ps = [t["p_gt_target"] for t in trs]
    check("C64", "FLAG 2024 sub-classes confirm the lattice robustness",
          abs(sc - 0.000445) < 1e-9 and 0.0006 < e_max < 0.0007 and 0.22 < max(meds) / 0.1176 * 100 < 0.28
          and min(ps) > 0.70,
          "half-range %.6f; equicorr peak rho=%.3f err=%.5f; lattice floor(rho=.5)=%.5f; all-entry median %.2f-%.2f%%, P %.2f-%.2f"
          % (sc, rho_max, e_max, lat_floor, 100 * min(meds) / 0.1176, 100 * max(meds) / 0.1176, min(ps), max(ps)))

    # C65: census 2026 + edition comparison
    cr = list(csv.DictReader(open(CENSUS, newline="")))
    assert len(cr) == n_entries and [r["id"] for r in cr] == [r["id"] for r in rows]
    fields = ["order_stated", "nonpert_stated", "mass_scheme_stated", "scale_evolution_stated", "continuation_stated"]
    counts = {k: sum(int(r[k]) for r in cr) for k in fields}
    complete = sum(1 for r in cr if all(int(r[k]) == 1 for k in fields))
    mean_fields = sum(counts.values()) / n_entries
    under = sum(summary[c]["under_covered"] for c in MULTI)
    n_multi = sum(summary[c]["n"] for c in MULTI)
    res["census"] = dict(counts=counts, complete=complete, mean_fields=float(mean_fields),
                         under_covered=int(under), n_multi=int(n_multi), n=int(n_entries))
    # 2024 numbers from the committed outputs
    R24 = json.load(open(os.path.join(ROOT, "outputs", "frame_average_results.json")))
    H24 = json.load(open(os.path.join(ROOT, "outputs", "theory_covariance_results.json")))
    C24 = json.load(open(os.path.join(ROOT, "outputs", "frame_census_results.json")))
    res["comparison_2024"] = dict(
        n_entries=36,
        aligned_all=R24["aligned_all"], aligned_nonlattice=R24["aligned_nonlattice"],
        floor_percent=R24["floor_percent"],
        floor_all=R24["floor_all"]["tot"], floor_nonlattice=R24["floor_nonlattice"]["tot"],
        hier_median=H24["primary"]["median"], hier_q16=H24["primary"]["q16"],
        hier_q84=H24["primary"]["q84"], hier_q975=H24["primary"]["q975"],
        hier_p=H24["primary"]["p_gt_target"], hier_alpha_mean=H24["primary"]["alpha_mean"],
        hier_alpha_sd=H24["primary"]["alpha_sd"],
        census=dict(counts=C24["field_counts"], mean_fields=float(C24["mean_fields_per_entry"]),
                    complete=len(C24["complete_frame_entries"])))
    check("C65", "census 2026: documentation does not improve; composition changes but floor rises",
          counts["order_stated"] == 32 and counts["nonpert_stated"] == 10 and complete == 0
          and under == 11 and n_multi == 35 and summary["PDF"]["under_covered"] == 3 and abs(mean_fields - 50 / 37) < 1e-9,
          "order %d, nonpert %d, mass %d, scale %d, cont %d of %d; complete 0/%d; mean %.2f; under-covered %d/%d (2024: 9/35); hadron n=10 s_c=%.4f (2024 7, 0.00175); EW n=1"
          % (counts["order_stated"], counts["nonpert_stated"], counts["mass_scheme_stated"],
             counts["scale_evolution_stated"], counts["continuation_stated"], n_entries, n_entries,
             mean_fields, under, n_multi, spreads["hadron"]))

    res["all_pass"] = bool(ok)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", os.path.relpath(OUT, ROOT), "| all_pass =", res["all_pass"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()