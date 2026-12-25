#!/usr/bin/env python3
"""correlation_bracket.py -- equicorrelation bracket, correlation no-go and target budget.

New in H21 (checks C87--C91):
  C87  Generalised equicorrelation closed form
         sigma_floor(rho) = [sum_c n_c / (s_c^2 (1+(n_c-1)rho))]^(-1/2)
       matches the numerical information for rho = 0, 0.5, 1 (non-lattice).
  C88  Bracket of the plug-in floor at fixed spreads: rho=1 (perfect correlation,
       current model) versus rho=0 (independent entries); also all-entry with the
       five FLAG sub-classes treated as independent entries.
  C89  Correlation no-go: no uniform rho in [0,1] reaches the 0.1% target at the
       observed spreads; even the independent limit is 2.37x (non-lattice) or
       2.01x (all, single lattice) above target (1.37x with five FLAG sub-classes).
  C90  Target reduction budget: uniform reduction of all spreads, and the
       reduction needed if only the single most leveraged family is improved.
  C91  Elasticity identity d ln sigma_floor / d ln s_c = +p_c (rho=1).

Outputs: outputs/correlation_bracket_results.json
"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
OUT = os.path.join(ROOT, "outputs", "correlation_bracket_results.json")
TARGET = 0.000118  # 0.1% of alpha_s(M_Z) = 0.1180

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
NL = [c for c in CATS if c != "lattice"]
FLAG_SUB = np.array([0.11848, 0.11782, 0.11871, 0.11826, 0.11863])
A0 = 0.1180

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        r["value"] = float(r["value"]); r["err"] = float(r["err"])
        rows.append(r)
counts = {c: sum(1 for r in rows if r["category"] == c) for c in CATS}
spreads = {}
for c in CATS:
    vals = [r["value"] for r in rows if r["category"] == c]
    spreads[c] = 0.5 * (max(vals) - min(vals)) if c != "lattice" else 0.5 * (FLAG_SUB.max() - FLAG_SUB.min())
spreads = {k: round(float(v), 6) for k, v in spreads.items()}


def info_closed(rho, cats, lat_n=1, ss=None):
    ss = spreads if ss is None else ss
    total = 0.0
    for c in cats:
        nn = counts[c] if c != "lattice" else lat_n
        total += nn / (ss[c] ** 2 * (1.0 + (nn - 1) * rho))
    return total


def floor_closed(rho, cats, lat_n=1, ss=None):
    return info_closed(rho, cats, lat_n, ss) ** -0.5


def floor_numeric(rho, cats):
    sel = [r for r in rows if r["category"] in cats]
    n = len(sel)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if sel[i]["category"] == sel[j]["category"]:
                s = spreads[sel[i]["category"]]
                if i == j:
                    C[i, j] = s ** 2
                else:
                    C[i, j] = rho * s ** 2
    Cp = np.linalg.pinv(C, rcond=1e-12)
    one = np.ones(n)
    return float(one @ Cp @ one) ** -0.5


checks = []
# C87 numerical match
max_rel = 0.0
for rho in [0.0, 0.5, 1.0]:
    fn = floor_numeric(rho, NL)
    fc = floor_closed(rho, NL)
    max_rel = max(max_rel, abs(fn - fc) / fc)
assert max_rel < 1e-10
checks.append(("C87", "Generalised equicorrelation floor equals the closed form",
               f"non-lat rho=0,0.5,1: max rel. dev. {max_rel:.1e}", "pass"))

# C88 bracket endpoints
ends = {}
for tag, rho, lat_n, cats in [("rho1_nl", 1.0, 1, NL), ("rho0_nl", 0.0, 1, NL),
                              ("rho1_all", 1.0, 1, CATS), ("rho0_all", 0.0, 1, CATS),
                              ("rho0_all_flag5", 0.0, 5, CATS)]:
    ends[tag] = floor_closed(rho, cats, lat_n)
assert abs(ends["rho0_nl"] / A0 * 100 - 0.237) < 0.002
assert abs(ends["rho0_all"] / A0 * 100 - 0.201) < 0.002
assert abs(ends["rho0_all_flag5"] / A0 * 100 - 0.137) < 0.002
checks.append(("C88", "Bracket of the plug-in floor: perfect correlation vs independent entries",
               f"rho=1: NL {ends['rho1_nl']/A0*100:.3f}%, all {ends['rho1_all']/A0*100:.3f}%; "
               f"rho=0: NL {ends['rho0_nl']/A0*100:.3f}%, all {ends['rho0_all']/A0*100:.3f}%, "
               f"all+FLAGx5 {ends['rho0_all_flag5']/A0*100:.3f}%", "pass"))

# C89 no rho in [0,1] reaches target
assert ends["rho0_nl"] > TARGET and ends["rho0_all"] > TARGET and ends["rho0_all_flag5"] > TARGET
checks.append(("C89", "Correlation no-go: no uniform rho in [0,1] reaches the 0.1% target",
               f"best case (rho=0): NL {ends['rho0_nl']/TARGET:.2f}x, all {ends['rho0_all']/TARGET:.2f}x, "
               f"all+FLAGx5 {ends['rho0_all_flag5']/TARGET:.2f}x target", "pass"))

# C90 target reduction budget
budget = {}
for tag, rho, lat_n, cats in [("rho1_nl", 1.0, 1, NL), ("rho0_nl", 0.0, 1, NL),
                              ("rho1_all", 1.0, 1, CATS), ("rho0_all", 0.0, 1, CATS),
                              ("rho0_all_flag5", 0.0, 5, CATS)]:
    f = ends[tag]
    lam = TARGET / f
    budget[tag] = {"floor": f, "uniform_remaining": lam, "uniform_reduction": 1 - lam}
# single-family-only improvement, non-lattice
single = {}
for rho in [1.0, 0.0]:
    tot = info_closed(rho, NL)
    f = tot ** -0.5
    T2 = (f / TARGET) ** 2
    d = {}
    for c in NL:
        pc = (counts[c] / (spreads[c] ** 2 * (1 + (counts[c] - 1) * rho))) / tot
        remain = (1 + (T2 - 1) / pc) ** -0.5
        d[c] = {"share": pc, "remaining": remain, "reduction": 1 - remain}
    best = min(d, key=lambda c: d[c]["reduction"])
    single[f"rho{int(rho)}"] = {"by_family": d, "best": best, "reduction": d[best]["reduction"]}
assert abs(single["rho1"]["reduction"] - 0.904) < 0.005
assert abs(single["rho0"]["reduction"] - 0.770) < 0.006
checks.append(("C90", "Target reduction budget: uniform vs single-family-only improvement",
               f"uniform reduction: NL {100*budget['rho1_nl']['uniform_reduction']:.1f}% (rho=1), "
               f"{100*budget['rho0_nl']['uniform_reduction']:.1f}% (rho=0), "
               f"all+FLAGx5 {100*budget['rho0_all_flag5']['uniform_reduction']:.1f}%; "
               f"best single family: {100*single['rho1']['reduction']:.1f}% (rho=1, {single['rho1']['best']}), "
               f"{100*single['rho0']['reduction']:.1f}% (rho=0, {single['rho0']['best']})", "pass"))

# C91 elasticity at rho=1
p_nl = {}
for c in NL:
    p_nl[c] = (counts[c] / (spreads[c] ** 2 * (1 + (counts[c] - 1) * 1.0))) / info_closed(1.0, NL)
max_err = 0.0
eps = 1e-6
for c in NL:
    sp = dict(spreads)
    sp[c] = spreads[c] * (1 + eps)
    sp2 = dict(spreads)
    sp2[c] = spreads[c] * (1 - eps)
    dln = (np.log(floor_closed(1.0, NL, ss=sp)) - np.log(floor_closed(1.0, NL, ss=sp2))) / (2 * eps)
    max_err = max(max_err, abs(dln - p_nl[c]))
assert max_err < 1e-5
checks.append(("C91", "Elasticity identity d ln sigma_floor / d ln s_c = +p_c at rho=1",
               f"max |numeric - p_c| = {max_err:.1e}; tau {p_nl['tau']:.4f}, jets {p_nl['jets']:.4f}", "pass"))

out = {
    "spreads": spreads,
    "counts": counts,
    "target": TARGET,
    "floors": ends,
    "pct": {k: 100 * v / A0 for k, v in ends.items()},
    "factors_above_target": {k: v / TARGET for k, v in ends.items()},
    "budget": budget,
    "single_family": single,
    "shares_rho1_nl": p_nl,
    "checks": checks,
    "all_pass": True,
}
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
for cid, what, obs, res in checks:
    print(f"{cid}  {what}\n      {obs}  [{res}]")
print("correlation_bracket: all checks passed")
