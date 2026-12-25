#!/usr/bin/env python3
"""
verify_frame_average.py -- frame-aligned (method-correlated) combination of the
36 alpha_s(M_Z) determinations entering the PDG 2024 world average.

Data: data/pdg2024_alpha_s_entries.csv (values transcribed from
PDG 2024 Review of Particle Physics, Sec. 9.4 "QCD" of
https://pdg.lbl.gov/2024/reviews/rpp2024-rev-qcd.pdf; PDG reference numbers in
the last column).  Asymmetric errors are symmetrised by taking the larger
side, as done by the PDG for the pre-averages.

Model (documented in the paper):
  For category c with entries i=1..n_c:
      a_i = A_c + delta_c + eps_i ,   delta_c ~ N(0, s_c^2),  eps_i ~ N(0, sigma_i^2)
  s_c = (max_i a_i - min_i a_i)/2  = observed within-category half-range
  (for lattice, where the PDG lists one number, s_c is the half-range of the
  five FLAG 2021 sub-classes quoted in the same section of the Review).
  The covariance matrix is block-diagonal: C_ij = s_c^2 + delta_ij sigma_i^2.
  The best linear unbiased estimator is w = C^-1 1 / (1^T C^-1 1).

Outputs: outputs/frame_average_results.json
Checks: C31-C41 (assertions with tolerances; exit code != 0 on failure).
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
OUT = os.path.join(ROOT, "outputs", "frame_average_results.json")

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
CAT_LABEL = {"tau": r"$\tau$ decays & low $Q^2$", "QQbar": r"$Q\bar Q$ bound states",
             "PDF": "PDF fits", "jets": r"$e^+e^-$ jets & shapes", "hadron": "hadron colliders",
             "EW": "electroweak", "lattice": "lattice"}

# PDG 2024 Table 9.1 (unweighted pre-averages) and Eqs. (9.23)-(9.25)
PDG_PRE = {
    "tau": (0.1173, 0.0017), "QQbar": (0.1181, 0.0037), "PDF": (0.1161, 0.0022),
    "jets": (0.1189, 0.0037), "hadron": (0.1168, 0.0027), "EW": (0.1203, 0.0028),
}
PDG_LATTICE = (0.1184, 0.0008)
PDG_NONLAT = (0.1175, 0.0010)   # Eq. (9.24)
PDG_WORLD = (0.1180, 0.0009)    # Eq. (9.25)
PDG_WEIGHTED_NONLAT = (0.1178, 0.0005)
# PDG 2024 Table 9.1, column 3 ("weighted" pre-average within each sub-field)
PDG_WEIGHTED_PRE = {
    "tau": (0.1174, 0.0009), "QQbar": (0.1177, 0.0011), "PDF": (0.1168, 0.0014),
    "jets": (0.1187, 0.0017), "hadron": (0.1169, 0.0014), "EW": (0.1203, 0.0016),
}
FLAG_SUB = np.array([0.11848, 0.11782, 0.11871, 0.11826, 0.11863])
FLAG_SUB_ERR = np.array([0.00081, 0.00165, 0.00128, 0.00200, 0.00133])


def load():
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            r["value"] = float(r["value"]); r["err"] = float(r["err"])
            rows.append(r)
    return rows


def half_range(vals):
    v = np.asarray(vals, float)
    return round((v.max() - v.min()) / 2.0, 6)


def combine(rows, spreads, scale=1.0, include_lattice=True, s_global=0.0):
    """BLUE with within-category fully correlated systematic s_c."""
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
    Cg = (s_global ** 2) * np.ones((n, n)) if s_global > 0 else np.zeros((n, n))
    Ct = C + Cf + Cg
    Ci = np.linalg.pinv(Ct)
    one = np.ones(n)
    w = Ci @ one / (one @ Ci @ one)
    est = float(w @ a)
    var = float(1.0 / (one @ Ci @ one))
    vq = float(w @ C @ w)
    vf = float(w @ (Cf + Cg) @ w)
    chi2 = float((a - est) @ Ci @ (a - est))
    return dict(est=est, tot=float(np.sqrt(var)), quoted=float(np.sqrt(max(vq, 0.0))),
                frame=float(np.sqrt(max(vf, 0.0))), chi2=chi2, dof=n - 1,
                chi2_per_dof=chi2 / (n - 1), n=n)


def main():
    rows = load()
    res = {"n_entries": len(rows), "checks": {}}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        res["checks"][cid] = {"name": name, "pass": bool(cond), "detail": detail}
        print(("PASS" if cond else "FAIL"), cid, name, "|", detail)
        ok = ok and bool(cond)

    # ---- category summary -------------------------------------------------
    summary = {}
    spreads = {}
    for c in CATS:
        rs = [r for r in rows if r["category"] == c]
        vals = [r["value"] for r in rs]; errs = [r["err"] for r in rs]
        if c == "lattice":
            s = half_range(FLAG_SUB)
            sub = dict(values=FLAG_SUB.tolist(), errs=FLAG_SUB_ERR.tolist())
        else:
            s = half_range(vals)
            sub = None
        spreads[c] = s
        mean_err = float(np.mean(errs))
        summary[c] = dict(n=len(rs), mean=float(np.mean(vals)), mean_err=mean_err,
                          half_range=s, ratio=float(s / mean_err),
                          under_covered=int(sum(1 for e in errs if round(float(e), 6) < round(float(s), 6))),
                          std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                          flag_sub=sub)
    res["categories"] = summary
    res["spreads_half_range"] = spreads

    # C31: reproduce PDG 2024 pre-averages from the 36 entries
    dev = {}
    for c, (v, e) in PDG_PRE.items():
        dev[c] = (round(summary[c]["mean"] - v, 6), round(summary[c]["mean_err"] - e, 6))
    dv = max(abs(summary[c]["mean"] - PDG_PRE[c][0]) for c in PDG_PRE)
    de = max(abs(summary[c]["mean_err"] - PDG_PRE[c][1]) for c in PDG_PRE)
    dv = max(dv, abs(summary["lattice"]["mean"] - PDG_LATTICE[0]))
    de = max(de, abs(summary["lattice"]["mean_err"] - PDG_LATTICE[1]))
    # Reconstruct the PDG "weighted" non-lattice entry (0.1178 +/- 0.0005) from
    # the six weighted pre-averages in Table 9.1, column 3.  Entry-level weighting
    # does not reproduce it because it is a second-stage combination of column 3.
    wvals = np.array([PDG_WEIGHTED_PRE[c][0] for c in PDG_PRE])
    werrs = np.array([PDG_WEIGHTED_PRE[c][1] for c in PDG_PRE])
    ww = 1.0 / werrs ** 2
    wmean = float(np.sum(ww * wvals) / np.sum(ww))
    werr = float(np.sqrt(1.0 / np.sum(ww)))
    # The PDG entry uses unrounded within-sub-field inputs; the six rounded
    # column-3 pre-averages reproduce it to within one unit of the last digit.
    wok = (abs(wmean - PDG_WEIGHTED_NONLAT[0]) <= 1.0e-4
           and abs(werr - PDG_WEIGHTED_NONLAT[1]) <= 5.0e-5)
    res["pdg_weighted_reproduction"] = {
        "pre_averages": {c: PDG_WEIGHTED_PRE[c] for c in PDG_PRE},
        "mean": wmean, "err": werr, "rounds_to": (round(wmean, 4), round(werr, 4)),
        "matches_pdg": bool(wok),
    }
    check("C31", "36 entries reproduce PDG 2024 Table 9.1 pre-averages; PDG weighted value reproduced from column-3 pre-averages",
          dv <= 1.0e-4 and de <= 2.0e-4 and wok,
          f"max|dmean|={dv:.1e}, max|derr|={de:.1e}; weighted col-3: {wmean:.5f}+/-{werr:.5f} (PDG 0.1178+/-0.0005; within 1 last digit)")
    res["reproduction_deviations"] = dev

    # C32: error coverage
    tot = sum(summary[c]["n"] for c in CATS if summary[c]["n"] > 1)
    und = sum(summary[c]["under_covered"] for c in CATS if summary[c]["n"] > 1)
    ratios = {c: round(summary[c]["ratio"], 4) for c in CATS if summary[c]["n"] > 1}
    check("C32", "error-coverage census", und == 9 and tot == 35,
          f"under-covered={und} of {tot}; half-range/mean-error ratios={ratios}")
    res["coverage"] = {"under_covered": und, "multi_entry_total": tot, "ratios": ratios,
                       "per_category_under": {c: summary[c]["under_covered"] for c in CATS}}

    # ---- BLUE combinations ------------------------------------------------
    comb_all = combine(rows, spreads, include_lattice=True)
    comb_nonlat = combine(rows, spreads, include_lattice=False)
    floor_all = combine(rows, spreads, scale=0.0, include_lattice=True)
    floor_nonlat = combine(rows, spreads, scale=0.0, include_lattice=False)
    naive_all = combine(rows, {c: 0.0 for c in CATS}, include_lattice=True)
    naive_nonlat = combine(rows, {c: 0.0 for c in CATS}, include_lattice=False)
    res["aligned_all"] = comb_all
    res["aligned_nonlattice"] = comb_nonlat
    res["floor_all"] = floor_all
    res["floor_nonlattice"] = floor_nonlat
    res["naive_weighted_all"] = naive_all
    res["naive_weighted_nonlattice"] = naive_nonlat
    res["pdg"] = {"nonlattice": PDG_NONLAT, "world": PDG_WORLD, "weighted_nonlattice": PDG_WEIGHTED_NONLAT}

    print("aligned all      :", {k: round(v, 5) if isinstance(v, float) else v for k, v in comb_all.items()})
    print("aligned nonlat   :", {k: round(v, 5) if isinstance(v, float) else v for k, v in comb_nonlat.items()})
    print("floor all        :", {k: round(v, 5) if isinstance(v, float) else v for k, v in floor_all.items()})
    print("floor nonlat     :", {k: round(v, 5) if isinstance(v, float) else v for k, v in floor_nonlat.items()})
    print("naive all        :", {k: round(v, 5) if isinstance(v, float) else v for k, v in naive_all.items()})
    print("naive nonlat     :", {k: round(v, 5) if isinstance(v, float) else v for k, v in naive_nonlat.items()})

    # C33: consistency (chi2/dof < 1; estimate compatible with PDG)
    check("C33", "frame-aligned combination is consistent",
          comb_all["chi2_per_dof"] < 1.0 and comb_nonlat["chi2_per_dof"] < 1.0
          and abs(comb_all["est"] - PDG_WORLD[0]) < 2.0e-4
          and abs(comb_nonlat["est"] - PDG_NONLAT[0]) < 5.0e-4,
          f"chi2/dof all={comb_all['chi2_per_dof']:.2f}, nonlat={comb_nonlat['chi2_per_dof']:.2f}; "
          f"est all={comb_all['est']:.5f} vs {PDG_WORLD[0]}, nonlat={comb_nonlat['est']:.5f} vs {PDG_NONLAT[0]}")

    # C34: quadrature decomposition exact
    qa = comb_all["quoted"] ** 2 + comb_all["frame"] ** 2 - comb_all["tot"] ** 2
    qn = comb_nonlat["quoted"] ** 2 + comb_nonlat["frame"] ** 2 - comb_nonlat["tot"] ** 2
    check("C34", "quoted + frame variances add exactly",
          abs(qa) < 1e-12 and abs(qn) < 1e-12, f"residual all={qa:.2e}, nonlat={qn:.2e}")

    # C35: convention floor (quoted errors removed, frame spreads retained)
    fl_all = floor_all["tot"] / floor_all["est"] * 100
    fl_non = floor_nonlat["tot"] / floor_nonlat["est"] * 100
    check("C35", "convention floor",
          0.25 < fl_all < 0.40 and 0.45 < fl_non < 0.70 and comb_nonlat["frame"] > comb_nonlat["quoted"],
          f"floor all={fl_all:.2f}%, floor non-lattice={fl_non:.2f}%; "
          f"non-lattice frame={comb_nonlat['frame']:.5f} vs quoted={comb_nonlat['quoted']:.5f}")
    res["floor_percent"] = {"all": fl_all, "nonlattice": fl_non}
    res["target_ratio"] = {"all": fl_all / 0.1, "nonlattice": fl_non / 0.1}

    # C36: robustness -- alternative spread definitions do not exceed the PDG error
    std_spreads = {c: round(summary[c]["std"], 6) for c in CATS}
    std_spreads["lattice"] = round(float(np.std(FLAG_SUB, ddof=1)), 6)
    alt_std_all = combine(rows, std_spreads, include_lattice=True)
    alt_std_nonlat = combine(rows, std_spreads, include_lattice=False)
    j93 = dict(spreads); j93["jets"] = 0.0105   # 9.3% same-data thrust envelope (absolute)
    alt_j93_all = combine(rows, j93, include_lattice=True)
    alt_j93_nonlat = combine(rows, j93, include_lattice=False)
    res["sensitivity"] = {"std_spreads": std_spreads, "std_all": alt_std_all,
                          "std_nonlattice": alt_std_nonlat,
                          "jets_9p3pct_all": alt_j93_all, "jets_9p3pct_nonlattice": alt_j93_nonlat}
    check("C36", "robustness to spread definition",
          alt_std_all["tot"] < PDG_WORLD[1] and alt_j93_all["tot"] < PDG_WORLD[1]
          and alt_std_nonlat["tot"] < PDG_NONLAT[1] and alt_j93_nonlat["tot"] < PDG_NONLAT[1],
          f"tot(all): std={alt_std_all['tot']:.5f}, jets9.3%={alt_j93_all['tot']:.5f}, PDG={PDG_WORLD[1]}; "
          f"tot(nonlat): std={alt_std_nonlat['tot']:.5f}, jets9.3%={alt_j93_nonlat['tot']:.5f}, PDG={PDG_NONLAT[1]}")


    # ---- C39: statistical calibration of s_c ------------------------------
    # (a) null expectation of the half-range for n independent Gaussian entries
    rng = np.random.default_rng(20261223)
    null = {}
    for n in (3, 5, 6, 7):
        sims = rng.standard_normal((200000, n))
        null[n] = float(np.mean(0.5 * (sims.max(axis=1) - sims.min(axis=1))))
    # (b) DerSimonian-Laird between-entry variance per multi-entry family
    dl = {}
    for c in CATS:
        if summary[c]["n"] < 2:
            continue
        rs = [r for r in rows if r["category"] == c]
        aa = np.array([r["value"] for r in rs]); ss = np.array([r["err"] for r in rs])
        wt = 1.0 / ss ** 2
        mu = (wt * aa).sum() / wt.sum()
        Q = float((wt * (aa - mu) ** 2).sum())
        Cdl = wt.sum() - (wt ** 2).sum() / wt.sum()
        tau2 = max(0.0, (Q - (len(rs) - 1)) / Cdl)
        dl[c] = dict(Q=round(Q, 3), dof=len(rs) - 1, tau2=float(tau2), sqrt_tau2=float(np.sqrt(tau2)))
    obs = {c: round(summary[c]["ratio"], 3) for c in CATS if summary[c]["n"] > 1}
    all_below = all(obs[c] <= null[summary[c]["n"]] for c in obs)
    all_dl_zero = all(dl[c]["tau2"] == 0.0 for c in dl)
    check("C39", "null calibration: observed half-range <= pure-noise expectation; DL tau2 = 0",
          all_below and all_dl_zero and abs(null[3] - 0.85) < 0.05 and abs(null[7] - 1.35) < 0.05,
          f"null E[s_c/sigma_bar] n=3,5,6,7: {null[3]:.2f},{null[5]:.2f},{null[6]:.2f},{null[7]:.2f}; "
          f"observed {min(obs.values()):.2f}-{max(obs.values()):.2f}; "
          f"DL tau2 = 0 in {sum(1 for c in dl if dl[c]['tau2'] == 0)} of {len(dl)} families")
    res["null_calibration"] = {"null_ratio": {str(k): round(v, 4) for k, v in null.items()},
                               "observed_ratio": obs, "dl": dl, "all_observed_below_null": all_below}

    # ---- C40: cross-family common systematic s_g ---------------------------
    glob = {}
    for sg in (0.0005, 0.0010):
        glob[f"{sg:.4f}"] = {
            "aligned_all": combine(rows, spreads, include_lattice=True, s_global=sg),
            "aligned_nonlattice": combine(rows, spreads, include_lattice=False, s_global=sg),
            "floor_all": combine(rows, spreads, scale=0.0, include_lattice=True, s_global=sg),
            "floor_nonlattice": combine(rows, spreads, scale=0.0, include_lattice=False, s_global=sg),
        }
    g05 = glob["0.0005"]["floor_nonlattice"]; g10 = glob["0.0010"]["floor_nonlattice"]
    check("C40", "cross-family common systematic raises the floor monotonically",
          floor_nonlat["tot"] * 1.20 < g05["tot"] < floor_nonlat["tot"] * 1.35
          and g10["tot"] > g05["tot"] * 1.35
          and glob["0.0005"]["aligned_nonlattice"]["tot"] > comb_nonlat["tot"]
          and glob["0.0010"]["aligned_nonlattice"]["tot"] > glob["0.0005"]["aligned_nonlattice"]["tot"],
          f"floor non-lattice: baseline {floor_nonlat['tot']:.5f} -> {g05['tot']:.5f} (s_g=0.0005) -> "
          f"{g10['tot']:.5f} (s_g=0.001); aligned non-lattice tot: {comb_nonlat['tot']:.5f} -> "
          f"{glob['0.0005']['aligned_nonlattice']['tot']:.5f} -> {glob['0.0010']['aligned_nonlattice']['tot']:.5f}")
    res["sensitivity"]["global_systematic"] = glob

    # ---- C41: floor sensitivity to spread definition and to lattice frame ---
    fl_std_all = combine(rows, std_spreads, scale=0.0, include_lattice=True)
    fl_std_nonlat = combine(rows, std_spreads, scale=0.0, include_lattice=False)
    fl_j93_all = combine(rows, j93, scale=0.0, include_lattice=True)
    fl_j93_nonlat = combine(rows, j93, scale=0.0, include_lattice=False)
    sp_nolat = dict(spreads); sp_nolat["lattice"] = 0.0
    all_lat_noframe = combine(rows, sp_nolat, include_lattice=True)
    check("C41", "floor sensitivity: spread definition and lattice frame term",
          0.24 < fl_std_all["tot"] / fl_std_all["est"] * 100 < 0.26
          and 0.42 < fl_std_nonlat["tot"] / fl_std_nonlat["est"] * 100 < 0.46
          and 0.30 < fl_j93_all["tot"] / fl_j93_all["est"] * 100 < 0.33
          and 0.54 < fl_j93_nonlat["tot"] / fl_j93_nonlat["est"] * 100 < 0.60
          and abs(all_lat_noframe["est"] - comb_all["est"]) < 1e-4,
          f"floor/%: std all={fl_std_all['tot']/fl_std_all['est']*100:.2f}, nonlat={fl_std_nonlat['tot']/fl_std_nonlat['est']*100:.2f}; "
          f"jets9.3% all={fl_j93_all['tot']/fl_j93_all['est']*100:.2f}, nonlat={fl_j93_nonlat['tot']/fl_j93_nonlat['est']*100:.2f}; "
          f"all-36 with lattice s_c=0: {all_lat_noframe['est']:.5f} +- {all_lat_noframe['tot']:.5f}")
    res["floor_sensitivity"] = {"std_all": fl_std_all, "std_nonlattice": fl_std_nonlat,
                                "jets_9p3pct_all": fl_j93_all, "jets_9p3pct_nonlattice": fl_j93_nonlat,
                                "all36_lattice_sc0": all_lat_noframe}

    res["all_pass"] = ok
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", os.path.relpath(OUT, ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
