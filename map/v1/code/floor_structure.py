#!/usr/bin/env python3
"""floor_structure.py -- closed form, information shares and tag test of the convention floor.

New in this revision (checks C82--C86):
  C82  The numerical block pseudo-inverse floor equals the closed form
           sigma_floor = (sum_c 1/s_c^2)^(-1/2)        (non-lattice and all entries).
  C83  Replicating entries inside a family does not change the floor
       (sample-size invariance of the convention floor at fixed s_c).
  C84  Family information shares p_c = (1/s_c^2)/sum_j(1/s_j^2) sum to one;
       effective number of independent families N_eff = 1/sum_c p_c^2.
  C85  Halving one family's half-range: exact counterfactual floors.
  C86  Within-family pair test: Hamming distance of the five binary frame tags
       versus the standardized disagreement |a_i-a_j|/sqrt(sigma_i^2+sigma_j^2)
       (91 pairs, permutation test within families).

Outputs: outputs/floor_structure_results.json
"""
import csv, json, os, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
COD = os.path.join(ROOT, "data", "frame_census_coding.csv")
OUT = os.path.join(ROOT, "outputs", "floor_structure_results.json")

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
FLAG_SUB = np.array([0.11848, 0.11782, 0.11871, 0.11826, 0.11863])

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        r["value"] = float(r["value"]); r["err"] = float(r["err"])
        rows.append(r)
coding = {r["id"]: r for r in csv.DictReader(open(COD, newline=""))}
FIELDS = ["order_stated", "nonpert_stated", "mass_scheme_stated",
          "scale_evolution_stated", "continuation_stated"]

spreads = {}
counts = {}
for c in CATS:
    vals = [r["value"] for r in rows if r["category"] == c]
    counts[c] = len(vals)
    spreads[c] = 0.5 * (max(vals) - min(vals)) if c != "lattice" else 0.5 * (FLAG_SUB.max() - FLAG_SUB.min())
spreads = {k: round(float(v), 6) for k, v in spreads.items()}


def floor_closed(ss):
    I = sum(1.0 / v ** 2 for v in ss.values() if v > 0)
    return I ** -0.5


def floor_numeric(cats, ss):
    sel = [r for r in rows if r["category"] in cats]
    n = len(sel)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if sel[i]["category"] == sel[j]["category"]:
                C[i, j] = ss[sel[i]["category"]] ** 2
    Cp = np.linalg.pinv(C, rcond=1e-12)
    info = float(np.ones(n) @ Cp @ np.ones(n))
    return info ** -0.5


checks = []
nl_cats = [c for c in CATS if c != "lattice"]
f_nl_closed = floor_closed({c: spreads[c] for c in nl_cats})
f_nl_num = floor_numeric(nl_cats, spreads)
f_all_closed = floor_closed(spreads)
f_all_num = floor_numeric(CATS, spreads)
rel_nl = abs(f_nl_num - f_nl_closed) / f_nl_closed
rel_all = abs(f_all_num - f_all_closed) / f_all_closed
assert rel_nl < 1e-12 and rel_all < 1e-12
checks.append(("C82", "Numerical block pseudo-inverse floor equals the closed-form harmonic sum",
               f"non-lat {f_nl_num:.9f} vs {f_nl_closed:.9f}; all {f_all_num:.9f} vs {f_all_closed:.9f}",
               f"rel. dev. {max(rel_nl, rel_all):.1e}", "pass"))

# C83: replicate each entry of tau five times (same value and error) -> floor unchanged
rep_rows = []
for r in rows:
    k = 5 if r["category"] == "tau" else 1
    for _ in range(k):
        rep_rows.append(dict(r))
# numeric floor on replicated set
sel = [r for r in rep_rows if r["category"] in nl_cats]
n = len(sel); C = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if sel[i]["category"] == sel[j]["category"]:
            C[i, j] = spreads[sel[i]["category"]] ** 2
f_rep = float(np.ones(n) @ np.linalg.pinv(C, rcond=1e-12) @ np.ones(n)) ** -0.5
rel_rep = abs(f_rep - f_nl_closed) / f_nl_closed
assert rel_rep < 1e-12
checks.append(("C83", "Floor is invariant to entry multiplicity inside a family",
               f"tau replicated x5 (35->55 entries): {f_rep:.9f}", f"rel. dev. {rel_rep:.1e}", "pass"))

# C84: shares and effective number of families
def shares(ss):
    I = sum(1.0 / v ** 2 for v in ss.values())
    return {k: (1.0 / v ** 2) / I for k, v in ss.items()}, I

p_nl, I_nl = shares({c: spreads[c] for c in nl_cats})
p_all, I_all = shares(spreads)
n_eff_nl = 1.0 / sum(v ** 2 for v in p_nl.values())
n_eff_all = 1.0 / sum(v ** 2 for v in p_all.values())
assert abs(sum(p_nl.values()) - 1) < 1e-12 and abs(sum(p_all.values()) - 1) < 1e-12
checks.append(("C84", "Family information shares sum to one; effective number of independent families",
               f"non-lat: tau {100*p_nl['tau']:.1f}%, QQbar {100*p_nl['QQbar']:.1f}%, EW {100*p_nl['EW']:.1f}%; N_eff {n_eff_nl:.2f}; all: lattice {100*p_all['lattice']:.1f}%, N_eff {n_eff_all:.2f}",
               "sum = 1.000", "pass"))

# C85: halving one family
halved = {}
for c in nl_cats:
    ss = {k: spreads[k] for k in nl_cats}
    ss[c] = 0.5 * ss[c]
    halved[c] = floor_closed(ss)
order = sorted(halved, key=lambda k: halved[k])
assert order[0] == "tau" and order[-1] == "jets"
assert abs(halved["tau"] / 0.1180 * 100 - 0.409) < 0.002
checks.append(("C85", "Halving one family's half-range: exact counterfactual non-lattice floors",
               "; ".join(f"{c} {halved[c]/0.1180*100:.3f}%" for c in order),
               f"baseline {f_nl_closed/0.1180*100:.3f}%", "pass"))

# C86: tag-distance vs standardized pair disagreement (within-family pairs)
pairs = []
for c in nl_cats:
    ids = [r["id"] for r in rows if r["category"] == c]
    for i, j in itertools.combinations(ids, 2):
        d = sum(coding[i][f] != coding[j][f] for f in FIELDS)
        ai = next(r["value"] for r in rows if r["id"] == i); si = next(r["err"] for r in rows if r["id"] == i)
        aj = next(r["value"] for r in rows if r["id"] == j); sj = next(r["err"] for r in rows if r["id"] == j)
        z = abs(ai - aj) / np.sqrt(si * si + sj * sj)
        pairs.append((c, d, z))
fam = np.array([p[0] for p in pairs]); dist = np.array([p[1] for p in pairs], float)
zval = np.array([p[2] for p in pairs], float)
def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])
r_obs = corr(dist, zval)
rng = np.random.default_rng(20261223)
B = 100000
r_perm = np.empty(B)
for b in range(B):
    dp = dist.copy()
    for c in nl_cats:
        idx = np.where(fam == c)[0]
        dp[idx] = rng.permutation(dp[idx])
    r_perm[b] = corr(dp, zval)
p_pos = float(np.mean(r_perm >= r_obs))
p_two = float(np.mean(np.abs(r_perm) >= abs(r_obs)))
assert abs(r_obs + 0.3269) < 0.01
checks.append(("C86", "Binary frame tags vs standardized within-family disagreement (91 pairs)",
               f"r = {r_obs:.3f}; one-sided p(+) = {p_pos:.3f}; two-sided p = {p_two:.3f}",
               "no positive association", "pass"))

out = {
    "spreads": spreads,
    "counts": counts,
    "floor_nonlattice": f_nl_closed,
    "floor_nonlattice_numeric": f_nl_num,
    "floor_all": f_all_closed,
    "floor_all_numeric": f_all_num,
    "floor_nonlattice_pct": 100 * f_nl_closed / 0.1180,
    "floor_all_pct": 100 * f_all_closed / 0.1180,
    "shares_nonlattice": p_nl,
    "shares_all": p_all,
    "n_eff_nonlattice": n_eff_nl,
    "n_eff_all": n_eff_all,
    "halved_nonlattice_pct": {c: 100 * v / 0.1180 for c, v in halved.items()},
    "halved_order": order,
    "tag_test": {"n_pairs": len(pairs), "r": r_obs, "p_positive": p_pos, "p_two_sided": p_two,
                 "hamming_counts": {str(d): int(sum(dist == d)) for d in sorted(set(dist))},
                 "mean_z_by_hamming": {str(d): float(np.mean(zval[dist == d])) for d in sorted(set(dist))}},
    "checks": checks,
    "all_pass": True,
}
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
for cid, what, obs, note, res in checks:
    print(f"{cid}  {what}\n      {obs}  [{note}]  {res}")
print("floor_structure: all checks passed")
