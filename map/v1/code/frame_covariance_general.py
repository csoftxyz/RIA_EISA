#!/usr/bin/env python3
"""frame_covariance_general.py -- structural bounds on the convention floor.

New in H27 (checks C102--C106), answering referee questions on the status of
the half-range, the source structure of the frame covariance, the partition
dependence and the prior calibration.

  C102 Extremality of the equicorrelated block: for every positive-definite
       correlation matrix R with unit diagonal, 1^T R^{-1} 1 >= 1, with
       equality iff R = 11^T.  Hence at fixed per-entry frame variances
       s_c^2 the perfectly correlated block gives the LARGEST floor
       (Sigma_c 1/s_c^2)^(-1/2); any non-singular correlation pattern can
       only lower it.  Verified on 2000 random PD correlation matrices.
  C103 Source-resolved factor covariance: for C_frame = B B^T the floor is
       [sum_c 1_c^T (B_c B_c^T)^+ 1_c]^(-1/2).  It is invariant under
       orthogonal rotations of the sources; if a family consists of r_c
       independent equicorrelated sub-clusters of scale s_c the floor is
       (sum_c r_c/s_c^2)^(-1/2).  Ladder r=1..n_c and uniform-r requirement.
  C104 Exhaustive partition atlas: all B_6 = 203 set partitions of the six
       non-lattice families.  The six-family baseline is the unique minimum
       (0.549%); every coarsening raises the floor; median 0.963%, maximum
       3.517%; 203/203 exceed the 0.1% target.
  C105 Frame-dilution budget: if only a fraction f of the within-family
       variance is frame (the rest independent data scatter), the floor
       scales as sqrt(f); the 0.1% target then requires f <= 3.3% (non-lattice,
       rho=1) or f <= 17.8% (rho=0).  Observed s_c are 1.2--4.2 times smaller
       than the same-data convention envelopes.
  C106 Prior-predictive calibration: observed half-ranges lie at the
       0.5--25th percentile of the prior predictive distribution of the
       theory-anchored half-normal priors (priors are wider than the data,
       not tuned to inflate the floor); the profile likelihood of every
       family is maximised at tau_f = 0, so the data-identified set for the
       floor extends down to zero.

Outputs: outputs/frame_covariance_general_results.json
"""
import csv, json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
OUT = os.path.join(ROOT, "outputs", "frame_covariance_general_results.json")
TARGET = 0.000118
A0 = 0.1180
CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
NL = [c for c in CATS if c != "lattice"]
FLAG_SUB = np.array([0.11848, 0.11782, 0.11871, 0.11826, 0.11863])

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        r["value"] = float(r["value"]); r["err"] = float(r["err"])
        rows.append(r)

vals = {c: [r["value"] for r in rows if r["category"] == c] for c in CATS}
vals["lattice"] = list(FLAG_SUB)
counts = {c: len(vals[c]) for c in CATS}
spreads = {c: round(0.5 * (max(vals[c]) - min(vals[c])), 6) for c in CATS}
assert abs(spreads["lattice"] - 0.000445) < 1e-6

def floor_from_s(sd):
    return 1.0 / math.sqrt(sum(1.0 / sd[c] ** 2 for c in sd))

FL_EQ_NL = floor_from_s({c: spreads[c] for c in NL})
FL_EQ_ALL = floor_from_s({c: spreads[c] for c in CATS})
assert abs(FL_EQ_NL - 0.0006482075) < 1e-9
assert abs(FL_EQ_ALL - 0.0003668684) < 1e-9

checks = []

# ---------------------------------------------------------------- C102
rng = np.random.default_rng(20261224)
min_info_ratio = np.inf
max_floor = 0.0
floors_rand = []
for _ in range(2000):
    info = 0.0
    for c in NL:
        k = counts[c]
        B = rng.normal(size=(k, k))
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        R = B @ B.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
        o = np.ones(k)
        q = float(o @ np.linalg.solve(R, o))
        min_info_ratio = min(min_info_ratio, q)
        info += q / spreads[c] ** 2
    fl = 1.0 / math.sqrt(info)
    floors_rand.append(fl)
    max_floor = max(max_floor, fl)
floors_rand = np.array(floors_rand)
assert min_info_ratio >= 1.0 - 1e-9, "Cauchy-Schwarz bound q>=1 violated"
assert max_floor <= FL_EQ_NL + 1e-12, "equicorrelated block is not the maximum floor"
# equality iff equicorrelated: R = 11^T gives q = 1 exactly
for c in NL:
    k = counts[c]
    R = np.ones((k, k))
    o = np.ones(k)
    q = float(o @ np.linalg.pinv(R) @ o)
    assert abs(q - 1.0) < 1e-12
# a non-equicorrelated, nonnegative example lowers the floor (C97 matrix embedded in one family)
R3 = np.array([[1.0, 0.0, 1 / np.sqrt(2)], [0.0, 1.0, 1 / np.sqrt(2)],
               [1 / np.sqrt(2), 1 / np.sqrt(2), 1.0]])
Re = R3 + 1e-6 * np.eye(3)
de = np.sqrt(np.diag(Re)); Re = Re / np.outer(de, de)
q3 = float(np.ones(3) @ np.linalg.inv(Re) @ np.ones(3))
assert q3 > 1.0
C102 = {
    "min_info_ratio_random": float(min_info_ratio),
    "max_floor_pct_random": float(100 * max_floor / A0),
    "median_floor_pct_random": float(100 * np.median(floors_rand) / A0),
    "equi_floor_pct_nl": float(100 * FL_EQ_NL / A0),
    "equi_floor_pct_all": float(100 * FL_EQ_ALL / A0),
    "example_q3_eps1e6": q3,
    "n_random": 2000,
}
checks.append(("C102", "Extremality of the equicorrelated block: any PD correlation structure with the same diagonal gives info >= 1/s_c^2 and floor <= the equicorrelated value",
               f"2000 random PD correlation matrices: min 1^T R^-1 1 = {min_info_ratio:.3f} (>=1), max floor {100*max_floor/A0:.3f}% vs equicorrelated {100*FL_EQ_NL/A0:.3f}% (non-lattice); median random {100*np.median(floors_rand)/A0:.3f}%; equality iff R=11^T",
               "pass"))

# ---------------------------------------------------------------- C103
# (a) orthogonal invariance of a rank-1 common source embedded in r dimensions
dev = 0.0
for c in NL:
    k = counts[c]
    for r in [1, 2, 3, 4]:
        Q, _ = np.linalg.qr(rng.normal(size=(r, r)))
        u = Q[:, 0]
        B = spreads[c] * np.ones((k, 1)) @ u[None, :]
        C = B @ B.T
        info = float(np.ones(k) @ np.linalg.pinv(C) @ np.ones(k))
        dev = max(dev, abs(info * spreads[c] ** 2 - 1.0))
assert dev < 1e-10
# (b) r_c independent equicorrelated clusters of scale s_c: info = r_c/s_c^2
cluster_info = {}
for c in NL:
    k = counts[c]
    n = counts[c]
    for r in range(1, k + 1):
        sizes = [len(a) for a in np.array_split(np.arange(k), r)]
        B = np.zeros((k, r))
        idx = 0
        for j, sz in enumerate(sizes):
            B[idx:idx + sz, j] = spreads[c]
            idx += sz
        C = B @ B.T
        info = float(np.ones(k) @ np.linalg.pinv(C) @ np.ones(k))
        assert abs(info * spreads[c] ** 2 - r) < 1e-9, (c, r, info)
    cluster_info[c] = True
# ladder with r_c = min(r, n_c), plus unbounded uniform r
ladder = {}
for r0 in [1, 2, 3, 4, 5, 6, 7]:
    sd = {c: spreads[c] / math.sqrt(min(r0, counts[c])) for c in NL}
    ladder[str(r0)] = {
        "floor_abs": floor_from_s(sd),
        "floor_pct": 100 * floor_from_s(sd) / A0,
        "factor_target": floor_from_s(sd) / TARGET,
    }
uniform = {}
for r0 in [1, 2, 3, 5, 10, 20, 30, 31]:
    sd = {c: spreads[c] / math.sqrt(r0) for c in NL}
    uniform[str(r0)] = {"floor_pct": 100 * floor_from_s(sd) / A0, "factor_target": floor_from_s(sd) / TARGET}
info_unit = sum(1.0 / spreads[c] ** 2 for c in NL)
r_needed = int(math.ceil(1.0 / (TARGET ** 2 * info_unit)))
assert r_needed == 31, r_needed
assert ladder["7"]["floor_pct"] < 0.2371 and ladder["1"]["floor_pct"] > 0.5492
C103 = {
    "orthogonality_dev": float(dev),
    "cluster_identity_holds": bool(all(cluster_info.values())),
    "ladder_capped": ladder,
    "uniform_r": uniform,
    "r_uniform_needed": r_needed,
    "info_unit": float(info_unit),
    "target_info": float(1.0 / TARGET ** 2),
    "factor_info_needed": float(1.0 / (TARGET ** 2 * info_unit)),
}
checks.append(("C103", "Source-resolved factor covariance: floor invariant under source rotations; r independent sub-clusters per family give (sum r_c/s_c^2)^(-1/2)",
               f"ladder (r_c=min(r,n_c)): r=1 {ladder['1']['floor_pct']:.3f}%, 2 {ladder['2']['floor_pct']:.3f}%, 3 {ladder['3']['floor_pct']:.3f}%, 4 {ladder['4']['floor_pct']:.3f}%, 7 {ladder['7']['floor_pct']:.3f}% (independent endpoint); uniform r needs r>={r_needed} per family ({C103['factor_info_needed']:.1f}x the single-source information) to reach 0.1%",
               "pass"))

# ---------------------------------------------------------------- C104
def set_partitions(elems):
    if not elems:
        yield []
        return
    first = elems[0]
    for rest in set_partitions(elems[1:]):
        for i in range(len(rest)):
            yield rest[:i] + [[first] + rest[i]] + rest[i + 1:]
        yield [[first]] + rest

parts = list(set_partitions(NL))
assert len(parts) == 203
def part_floor(part):
    sd = []
    for grp in part:
        vv = sum((vals[c] for c in grp), [])
        sd.append(0.5 * (max(vv) - min(vv)))
    return 1.0 / math.sqrt(sum(1.0 / x ** 2 for x in sd))

recs = []
for p in parts:
    recs.append((len(p), part_floor(p)))
arr = np.array([x[1] for x in recs])
arr_pct = 100 * arr / A0
assert abs(arr_pct.min() - 100 * FL_EQ_NL / A0) < 1e-9
assert int((arr_pct <= arr_pct.min() + 1e-9).sum()) == 1
assert (arr_pct > 0.1).all()  # all 203 above 0.1%
# strict monotonicity under every pairwise merge
for p in parts:
    if len(p) == 1:
        continue
    f0 = part_floor(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            q = [g for k, g in enumerate(p) if k not in (i, j)] + [p[i] + p[j]]
            assert part_floor(q) > f0 + 1e-12, "merge did not raise the floor"
by_k = {}
STIRLING = {1: 1, 2: 31, 3: 90, 4: 65, 5: 15, 6: 1}
for k in range(1, 7):
    a = arr_pct[[x[0] == k for x in recs]]
    assert len(a) == STIRLING[k]
    by_k[str(k)] = {"count": int(len(a)), "min": float(a.min()), "median": float(np.median(a)),
                    "max": float(a.max())}
C104 = {
    "n_partitions": 203, "by_k": by_k,
    "overall_min": float(arr_pct.min()), "overall_median": float(np.median(arr_pct)),
    "overall_max": float(arr_pct.max()), "n_above_target": int((arr_pct > 0.1).sum()),
    "unique_min": True, "merge_monotone": True,
}
checks.append(("C104", "Exhaustive partition atlas: all 203 set partitions of the six non-lattice families; baseline is the unique minimum and every coarsening raises the floor",
               f"min {arr_pct.min():.3f}% (6 blocks, unique), median {np.median(arr_pct):.3f}%, max {arr_pct.max():.3f}% (1 block), 203/203 above 0.1%; by k=2..5 min {by_k['2']['min']:.3f}/{by_k['3']['min']:.3f}/{by_k['4']['min']:.3f}/{by_k['5']['min']:.3f}%",
               "pass"))

# ---------------------------------------------------------------- C105
def dil_threshold(f0):
    return (TARGET / f0) ** 2
dil = {
    "rho1_nl": {"floor_pct": 100 * FL_EQ_NL / A0, "f_star_pct": 100 * dil_threshold(FL_EQ_NL)},
    "rho1_all": {"floor_pct": 100 * FL_EQ_ALL / A0, "f_star_pct": 100 * dil_threshold(FL_EQ_ALL)},
}
# rho=0 independent endpoints from the bracket files (recompute the closed forms)
sd0 = {c: spreads[c] / math.sqrt(counts[c]) for c in NL}
fl0_nl = floor_from_s(sd0)
sd0a = dict(sd0); sd0a["lattice"] = spreads["lattice"]
fl0_all = floor_from_s(sd0a)
sd0f = dict(sd0); sd0f["lattice"] = spreads["lattice"] / math.sqrt(5)
fl0_flag5 = floor_from_s(sd0f)
dil["rho0_nl"] = {"floor_pct": 100 * fl0_nl / A0, "f_star_pct": 100 * dil_threshold(fl0_nl)}
dil["rho0_all"] = {"floor_pct": 100 * fl0_all / A0, "f_star_pct": 100 * dil_threshold(fl0_all)}
dil["rho0_all_flag5"] = {"floor_pct": 100 * fl0_flag5 / A0, "f_star_pct": 100 * dil_threshold(fl0_flag5)}
assert abs(dil["rho0_all"]["floor_pct"] - 0.2006) < 0.002
assert abs(dil["rho0_all_flag5"]["floor_pct"] - 0.1374) < 0.002
# check scaling explicitly: floor(sqrt(f)*s) = sqrt(f)*floor(s)
f_test = 0.07
sd_f = {c: spreads[c] * math.sqrt(f_test) for c in NL}
assert abs(floor_from_s(sd_f) - math.sqrt(f_test) * FL_EQ_NL) < 1e-15
assert abs(math.sqrt(dil["rho1_nl"]["f_star_pct"] / 100) * FL_EQ_NL - TARGET) < 1e-12
assert 3.0 < dil["rho1_nl"]["f_star_pct"] < 3.5 and 17.0 < dil["rho0_nl"]["f_star_pct"] < 18.0
env_tau = 1.3            # FOPT-CIPT difference at M_Z in %
env_jets = 9.3           # same-data thrust envelope in %
s_tau_pct = 100 * spreads["tau"] / A0
s_jets_pct = 100 * spreads["jets"] / A0
ratio_tau = env_tau / s_tau_pct
ratio_jets = env_jets / s_jets_pct
assert ratio_tau > 1 and ratio_jets > 1
C105 = {"dilution": dil, "tau_envelope_over_sc": float(ratio_tau), "jets_envelope_over_sc": float(ratio_jets),
        "s_tau_pct": float(s_tau_pct), "s_jets_pct": float(s_jets_pct)}
checks.append(("C105", "Frame-dilution budget: if only a fraction f of the spread is frame, floor scales as sqrt(f); target needs f <= 3.3% (rho=1, NL) or 17.8% (rho=0, NL)",
               f"f* = {dil['rho1_nl']['f_star_pct']:.1f}% (NL, rho=1), {dil['rho1_all']['f_star_pct']:.1f}% (all), {dil['rho0_nl']['f_star_pct']:.1f}% (NL, rho=0), {dil['rho0_all']['f_star_pct']:.1f}% (all); same-data envelopes exceed s_c by {ratio_tau:.2f}x (tau) and {ratio_jets:.2f}x (jets)",
               "pass"))

# ---------------------------------------------------------------- C106
import theory_covariance as TC
data, lat = TC.load()
rngp = np.random.default_rng(20261224)
NPP = 200000
prior_pred = {}
profile_zero = {}
for c, (a, s) in data.items():
    b = TC.B_ANCHOR[c]
    tau = np.abs(rngp.normal(0.0, b, NPP))
    z0 = rngp.normal(size=NPP)
    Z = rngp.normal(size=(NPP, len(a)))
    X = s[None, :] * Z + tau[:, None] * z0[:, None]
    hr = 0.5 * (X.max(1) - X.min(1))
    obs = 0.5 * (a.max() - a.min())
    pct = float(100.0 * (hr < obs).mean())
    assert pct < 50.0, "prior predictive is not wider than the observed spread"
    prior_pred[c] = {"observed": float(obs), "prior_median": float(np.median(hr)),
                     "prior_q05": float(np.percentile(hr, 5)), "prior_q95": float(np.percentile(hr, 95)),
                     "obs_percentile": pct}
    # profile likelihood maximised at tau = 0
    taus = np.linspace(0.0, TC.TMAX, TC.NT)
    alphas = np.linspace(TC.ALPHA_LO, TC.ALPHA_HI, TC.NA)
    ll = TC.loglik(a, s, alphas, taus).max(0)
    profile_zero[c] = bool(int(np.argmax(ll)) == 0)
assert all(profile_zero.values())
C106 = {"prior_predictive": prior_pred, "profile_peak_at_zero": profile_zero,
        "min_pct": float(min(v["obs_percentile"] for v in prior_pred.values())),
        "max_pct": float(max(v["obs_percentile"] for v in prior_pred.values()))}
checks.append(("C106", "Prior-predictive calibration: observed half-ranges lie in the low tail of the theory-anchored prior predictive; profile likelihood peaks at tau=0",
               f"observed s_c percentiles {min(v['obs_percentile'] for v in prior_pred.values()):.1f}--{max(v['obs_percentile'] for v in prior_pred.values()):.1f}% of the prior predictive; prior medians {min(v['prior_median'] for v in prior_pred.values())*1e3:.2f}--{max(v['prior_median'] for v in prior_pred.values())*1e3:.2f}x10^-3 vs observed {min(v['observed'] for v in prior_pred.values())*1e3:.2f}--{max(v['observed'] for v in prior_pred.values())*1e3:.2f}; profile maximum at tau=0 in all six families",
               "pass"))

out = {"spreads": spreads, "counts": counts,
       "extremality": C102, "source_resolved": C103, "partition_atlas": C104,
       "dilution": C105, "prior_calibration": C106,
       "checks": checks, "all_pass": True}
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
for cid, what, obs, res in checks:
    print(f"{cid}  {what}\n      {obs}  [{res}]")
print("frame_covariance_general: all checks passed")
