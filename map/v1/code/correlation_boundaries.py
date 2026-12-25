#!/usr/bin/env python3
"""correlation_boundaries.py -- boundaries of the no-go and external-test power.

New in H24 (checks C97--C101):
  C97  The nonnegative-correlation no-go is specific to the equicorrelation
       family.  An explicit nonnegative PSD correlation matrix whose null
       vector has nonzero projection on 1 makes 1^T R^{-1} 1 diverge as the
       matrix approaches singularity.
  C98  Negative uniform equicorrelation: PSD boundary -1/(n_max-1) = -1/6;
       floor-limit threshold to reach 0.1% and finite-error value at the
       boundary.
  C99  Target rescaling: for any benchmark tau the required fractional
       reduction is 1 - tau/sigma and the family ranking is unchanged.
  C100 Tag test uncertainty: bootstrap interval for the tag-distance
       correlation, Mann-Whitney comparison of high/low Hamming pairs, and
       documentation-count rank correlation.
  C101 Power of the ALEPH raw-data cross-check relative to the 0.1% target
       and to the frame-aligned error.

Outputs: outputs/correlation_boundaries_results.json
"""
import csv, itertools, json, os
import numpy as np
from scipy.optimize import brentq
from scipy.stats import mannwhitneyu, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
COD = os.path.join(ROOT, "data", "frame_census_coding.csv")
OUT = os.path.join(ROOT, "outputs", "correlation_boundaries_results.json")
TARGET = 0.000118
A0 = 0.1180
CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
NL = [c for c in CATS if c != "lattice"]
FLAG_SUB = np.array([0.11848, 0.11782, 0.11871, 0.11826, 0.11863])
FLAG_ERR = np.array([0.00081, 0.00165, 0.00128, 0.00200, 0.00133])

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        r["value"] = float(r["value"]); r["err"] = float(r["err"])
        rows.append(r)
counts = {c: sum(1 for r in rows if r["category"] == c) for c in CATS}
spreads = {}
for c in CATS:
    if c == "lattice":
        spreads[c] = round(0.5 * float(FLAG_SUB.max() - FLAG_SUB.min()), 6)
    else:
        vals = [r["value"] for r in rows if r["category"] == c]
        spreads[c] = round(0.5 * (max(vals) - min(vals)), 6)

checks = []

# ---------------------------------------------------------------- C97
R = np.array([[1.0, 0.0, 1.0 / np.sqrt(2)],
              [0.0, 1.0, 1.0 / np.sqrt(2)],
              [1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 1.0]])
one = np.ones(3)
eig = np.linalg.eigvalsh(R)
v = np.array([1.0, 1.0, -np.sqrt(2.0)])
assert np.max(np.abs(R @ v)) < 1e-12
assert abs(one @ v - (2.0 - np.sqrt(2.0))) < 1e-12
info_by_eps = {}
for eps in [1e-6, 1e-7, 1e-8]:
    Re = R + eps * np.eye(3)
    D = np.sqrt(np.diag(Re))
    Rc = Re / np.outer(D, D)
    info = float(one @ np.linalg.inv(Rc) @ one)
    info_by_eps[eps] = info
    assert np.all(Rc >= -1e-15)
    assert abs(info * eps - (one @ v) ** 2 / (v @ v)) < 0.05 * info * eps
assert info_by_eps[1e-8] > info_by_eps[1e-7] > info_by_eps[1e-6]
checks.append(("C97", "Non-equicorrelation counterexample: nonnegative PSD R with divergent 1^T R^{-1} 1",
               f"eigs {eig[0]:.1e},{eig[1]:.2f},{eig[2]:.2f}; 1.v={one@v:.3f}; 1^T R^-1 1 at eps=1e-6,1e-7,1e-8: "
               f"{info_by_eps[1e-6]:.0f}, {info_by_eps[1e-7]:.0f}, {info_by_eps[1e-8]:.0f}", "pass"))

# ---------------------------------------------------------------- C98
nmax = max(counts[c] for c in CATS)
rho_bound = -1.0 / (nmax - 1)
assert abs(rho_bound + 1.0 / 6.0) < 1e-12

def floor_rho(rho, cats, split=False):
    tot = 0.0
    for c in cats:
        s = spreads[c]
        n = 5.0 if (c == "lattice" and split) else float(counts[c])
        tot += n / (s ** 2 * (1.0 + (n - 1.0) * rho))
    return tot ** -0.5

def sigma_fin(rho, cats, split=False):
    tot = 0.0
    for c in cats:
        s = spreads[c]
        sig = FLAG_ERR.copy() if (c == "lattice" and split) else np.array([r["err"] for r in rows if r["category"] == c])
        A = float(np.sum(1.0 / (sig ** 2 + s ** 2 * (1.0 - rho))))
        tot += A / (1.0 + rho * s ** 2 * A)
    return tot ** -0.5

neg = {}
# correlation-block PSD edge (quoted errors removed): rho >= -1/(n_max-1)
for tag, cats, split in [("nl", NL, False), ("all", CATS, False), ("all_flag5", CATS, True)]:
    root = brentq(lambda r: floor_rho(r, cats, split) - TARGET, rho_bound + 1e-12, -1e-12)
    f0 = floor_rho(0.0, cats, split)
    fin0 = sigma_fin(0.0, cats, split)
    fin_edge = sigma_fin(rho_bound + 1e-9, cats, split)
    assert root < 0.0 and root > rho_bound
    assert floor_rho(root, cats, split) <= TARGET * (1 + 1e-8)
    neg[tag] = {"floor_rho_star": float(root), "distance_to_block_edge": float(root - rho_bound),
                "floor_rho0_pct": float(f0 / A0 * 100), "finite_rho0_pct": float(fin0 / A0 * 100),
                "finite_at_block_edge_pct": float(fin_edge / A0 * 100),
                "finite_at_block_edge_factor": float(fin_edge / TARGET)}

# With quoted errors retained, diag(sigma_i^2) extends the PSD domain below the
# correlation-block edge.  Each family block is singular when
#   f_c(rho) = 1 + rho s_c^2 A_c(rho) = 0.
def det_factor(c, rho, split=False):
    s = spreads[c]
    sig = FLAG_ERR.copy() if (c == "lattice" and split) else np.array([r["err"] for r in rows if r["category"] == c])
    A = float(np.sum(1.0 / (sig ** 2 + s ** 2 * (1.0 - rho))))
    return 1.0 + rho * s ** 2 * A

singular = {}
for c in NL:
    # scan for the largest negative root (closest to zero) of det_factor
    grid = np.linspace(-3.0, -1e-6, 12001)
    vals = np.array([det_factor(c, r) for r in grid])
    idx = np.where(np.diff(np.sign(vals)) != 0)[0]
    assert len(idx) >= 1, c
    roots = [brentq(lambda r: det_factor(c, r), grid[i], grid[i + 1]) for i in idx]
    singular[c] = float(max(roots))
finite_psd_edge = max(singular.values())
assert abs(finite_psd_edge + 0.306733) < 0.002
# finite-error negative threshold to reach target, just inside the singular edge
neg["finite_psd_edge"] = float(finite_psd_edge)
neg["singular_by_family"] = singular
for tag, cats in [("nl", NL), ("all", CATS)]:
    rstar = brentq(lambda r: sigma_fin(r, cats) - TARGET, finite_psd_edge + 1e-9, -1e-9)
    assert rstar < -0.30 and rstar > finite_psd_edge
    neg[tag]["finite_rho_star"] = float(rstar)
assert abs(neg["nl"]["finite_rho_star"] + 0.3030) < 0.002
assert abs(neg["all"]["finite_rho_star"] + 0.3029) < 0.002
checks.append(("C98", "Negative equicorrelation: floor-limit threshold vs finite-error PSD edge",
               f"block edge {rho_bound:.4f}; floor reaches 0.1% at rho={neg['nl']['floor_rho_star']:.4f} (NL), "
               f"{neg['all']['floor_rho_star']:.4f} (all); finite covariance singular at {finite_psd_edge:.4f} (PDF family), "
               f"finite threshold rho={neg['nl']['finite_rho_star']:.4f} (NL)/{neg['all']['finite_rho_star']:.4f} (all); "
               f"at block edge total {neg['nl']['finite_at_block_edge_pct']:.3f}%/{neg['all']['finite_at_block_edge_pct']:.3f}%", "pass"))

targets = [0.000059, 0.000118, 0.000236]
base = {"nl_rho1": floor_rho(1.0, NL), "nl_rho0": floor_rho(0.0, NL),
        "all_rho1": floor_rho(1.0, CATS), "all_rho0": floor_rho(0.0, CATS)}
rescale = {}
for tau in targets:
    rescale[tau] = {k: float(1.0 - tau / val) for k, val in base.items()}
    for k, val in base.items():
        assert 0 < rescale[tau][k] < 1
for k in base:
    assert rescale[targets[0]][k] > rescale[targets[1]][k] > rescale[targets[2]][k]
for k in ["nl_rho1", "nl_rho0"]:
    assert abs((base[k] / targets[0]) / (base[k] / targets[1]) - 2.0) < 1e-12

checks.append(("C99", "Target rescaling: fractional reduction 1 - tau/sigma and family ranking are target-independent",
               f"for tau=0.1%: NL rho=1 {rescale[TARGET]['nl_rho1']*100:.1f}%, rho=0 {rescale[TARGET]['nl_rho0']*100:.1f}%; "
               f"tau=0.05% gives {rescale[targets[0]]['nl_rho1']*100:.1f}%/{rescale[targets[0]]['nl_rho0']*100:.1f}%", "pass"))

# ---------------------------------------------------------------- C100
coding = {r["id"]: r for r in csv.DictReader(open(COD, newline=""))}
FIELDS = ["order_stated", "nonpert_stated", "mass_scheme_stated", "scale_evolution_stated", "continuation_stated"]
pairs = []
for c in NL:
    ids = [r["id"] for r in rows if r["category"] == c]
    for i, j in itertools.combinations(ids, 2):
        d = sum(coding[i][f] != coding[j][f] for f in FIELDS)
        ai = next(r["value"] for r in rows if r["id"] == i); si = next(r["err"] for r in rows if r["id"] == i)
        aj = next(r["value"] for r in rows if r["id"] == j); sj = next(r["err"] for r in rows if r["id"] == j)
        z = abs(ai - aj) / np.sqrt(si * si + sj * sj)
        doc = sum(int(coding[i][f]) + int(coding[j][f]) for f in FIELDS)
        pairs.append((c, d, z, doc))
dist = np.array([p[1] for p in pairs], float)
zval = np.array([p[2] for p in pairs], float)
doc = np.array([p[3] for p in pairs], float)
r_obs = float(np.corrcoef(dist, zval)[0, 1])
rng = np.random.default_rng(20261223)
bs = []
for _ in range(20000):
    idx = rng.integers(0, len(zval), len(zval))
    bs.append(np.corrcoef(dist[idx], zval[idx])[0, 1])
ci = np.percentile(bs, [2.5, 97.5])
mw = mannwhitneyu(zval[dist <= 1], zval[dist >= 2], alternative="less")
rho_doc = spearmanr(doc, zval)
assert ci[1] < 0.0, "tag correlation CI should exclude positive values"
assert mw.pvalue > 0.5, "no significant positive separation"
checks.append(("C100", "Tag test uncertainty: negative association is bounded away from zero; no positive predictive power",
               f"r={r_obs:.3f}, bootstrap 95% CI [{ci[0]:.3f},{ci[1]:.3f}]; mean z at Hamming<=1 {zval[dist<=1].mean():.2f} "
               f"vs >=2 {zval[dist>=2].mean():.2f} (one-sided p={mw.pvalue:.3f}); documentation-count Spearman rho={rho_doc.statistic:.2f} (p={rho_doc.pvalue:.2f})", "pass"))

# ---------------------------------------------------------------- C101
aleph = 0.1212; aleph_err = 0.0045
frame_all = 0.11807; frame_all_err = 0.00060
z_res = (aleph - frame_all) / np.sqrt(aleph_err ** 2 + frame_all_err ** 2)
power = {
    "aleph_err_over_target": float(aleph_err / TARGET),
    "aleph_err_over_frame_err": float(aleph_err / frame_all_err),
    "fisher_fraction_of_target": float((TARGET / aleph_err) ** 2),
    "z_vs_frame_aligned": float(z_res),
    "aleph_pct": float(aleph_err / aleph * 100),
}
assert abs(z_res - 0.69) < 0.05
checks.append(("C101", "Power of the single raw-data cross-check: ALEPH cannot resolve the floor or the target",
               f"raw fit 0.1212+-0.0045 ({power['aleph_pct']:.1f}%): error is {power['aleph_err_over_target']:.0f}x target and "
               f"{power['aleph_err_over_frame_err']:.1f}x the frame-aligned error; Fisher fraction (target/err)^2 = {power['fisher_fraction_of_target']:.1e}; "
               f"residual to frame-aligned value {z_res:.2f} sigma", "pass"))

out = {
    "spreads": spreads, "counts": counts,
    "counterexample": {"matrix": R.tolist(), "eigs": eig.tolist(), "null_vector": v.tolist(),
                        "one_dot_v": float(one @ v), "info_by_eps": {str(k): float(x) for k, x in info_by_eps.items()}},
    "negative_equicorrelation": neg,
    "target_rescale_reduction": {str(k): v for k, v in rescale.items()},
    "tag_test_extended": {"r": r_obs, "bootstrap_ci": [float(ci[0]), float(ci[1])],
                          "mw_p_less": float(mw.pvalue), "mean_z_low": float(zval[dist <= 1].mean()),
                          "mean_z_high": float(zval[dist >= 2].mean()), "doc_spearman": float(rho_doc.statistic),
                          "doc_spearman_p": float(rho_doc.pvalue)},
    "aleph_power": power,
    "checks": checks, "all_pass": True,
}
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
for cid, what, obs, res in checks:
    print(f"{cid}  {what}\n      {obs}  [{res}]")
print("correlation_boundaries: all checks passed")
