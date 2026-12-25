#!/usr/bin/env python3
"""finite_spread_equicorr.py -- exact equicorrelation bracket with finite quoted errors.

New in H22 (checks C92--C95):
  C92  Block information identity for C_c(rho)=diag(sigma_i^2)+s_c^2[(1-rho)I+rho 11^T]:
         Q_c(rho) = A_c / (1 + rho s_c^2 A_c),
         A_c      = sum_i 1 / (sigma_i^2 + s_c^2 (1-rho)).
       Matches the numerical block inverse at rho = 0, 0.5, 1 (non-lattice).
  C93  Exact finite-error bracket of the frame-aligned total:
       rho=1 (current model) versus rho=0 (independent entries).
  C94  Finite-error no-go: the most favourable endpoint remains above 0.1%.
  C95  Entry-multiplicity requirement: at rho=0 the floor/total scales as k^-1/2
       when every family's entry count is multiplied by k; required k to reach
       0.1% at fixed spreads and at fixed quoted errors, and for enlarging a
       single non-lattice family.
  C96  Family-specific rho_c in [0,1]: the minimum over the hypercube is at
       rho_c=0 for all families (2000 random vectors checked).

Outputs: outputs/finite_spread_equicorr_results.json
"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv")
OUT = os.path.join(ROOT, "outputs", "finite_spread_equicorr_results.json")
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


def block_info_finite(rho, c, flag_split=False):
    """Exact 1^T C_c(rho)^-1 1 for family c with finite quoted errors."""
    s = spreads[c]
    if c == "lattice" and flag_split:
        sig = FLAG_ERR.copy()
    elif c == "lattice":
        sig = np.array([r["err"] for r in rows if r["category"] == c])
    else:
        sig = np.array([r["err"] for r in rows if r["category"] == c])
    A = float(np.sum(1.0 / (sig ** 2 + s ** 2 * (1.0 - rho))))
    return A / (1.0 + rho * s ** 2 * A)


def info_finite(rho, cats, flag_split=False):
    tot = 0.0
    for c in cats:
        tot += block_info_finite(rho, c, flag_split)
    return tot


def sigma_finite(rho, cats, flag_split=False):
    return info_finite(rho, cats, flag_split) ** -0.5


def sigma_numeric(rho, cats):
    """Reference: assemble the full covariance and invert it numerically."""
    sel = [r for r in rows if r["category"] in cats]
    n = len(sel)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if sel[i]["category"] == sel[j]["category"]:
                s = spreads[sel[i]["category"]]
                if i == j:
                    C[i, j] = sel[i]["err"] ** 2 + s ** 2
                else:
                    C[i, j] = rho * s ** 2
    Cp = np.linalg.pinv(C, rcond=1e-14)
    one = np.ones(n)
    return float(one @ Cp @ one) ** -0.5


checks = []
# C92 exact identity vs numerical matrix
max_rel = 0.0
for rho in [0.0, 0.5, 1.0]:
    fn = sigma_numeric(rho, NL)
    fc = sigma_finite(rho, NL)
    max_rel = max(max_rel, abs(fn - fc) / fc)
assert max_rel < 1e-10
checks.append(("C92", "Exact finite-error equicorrelation block information matches numerical inverse",
               f"non-lat rho=0,0.5,1: max rel. dev. {max_rel:.1e}", "pass"))

# C93 finite-error bracket endpoints
fin = {}
for tag, rho, split in [("rho1_nl", 1.0, False), ("rho0_nl", 0.0, False),
                        ("rho1_all", 1.0, False), ("rho0_all", 0.0, False),
                        ("rho0_all_flag5", 0.0, True)]:
    cats = NL if tag.endswith("_nl") else CATS
    fin[tag] = sigma_finite(rho, cats, flag_split=split)
assert abs(fin["rho0_nl"] / A0 * 100 - 0.4197) < 0.002
assert abs(fin["rho1_nl"] / A0 * 100 - 0.6645) < 0.002
assert abs(fin["rho0_all"] / A0 * 100 - 0.3692) < 0.002
assert abs(fin["rho1_all"] / A0 * 100 - 0.5047) < 0.002
assert abs(fin["rho0_all_flag5"] / A0 * 100 - 0.3231) < 0.002
checks.append(("C93", "Finite-error bracket: frame-aligned total at rho=1 vs independent endpoint rho=0",
               f"rho=1: NL {fin['rho1_nl']/A0*100:.3f}%, all {fin['rho1_all']/A0*100:.3f}%; "
               f"rho=0: NL {fin['rho0_nl']/A0*100:.3f}%, all {fin['rho0_all']/A0*100:.3f}%, "
               f"all+FLAGx5 {fin['rho0_all_flag5']/A0*100:.3f}%", "pass"))

# C94 finite-error no-go: scan rho on [0,1] and check the minimum is at rho=0
rhos = np.linspace(0.0, 1.0, 101)
grid = {}
for tag, cats, split in [("nl", NL, False), ("all", CATS, False), ("all_flag5", CATS, True)]:
    vals = np.array([sigma_finite(float(r), cats, split) for r in rhos])
    assert np.all(np.diff(vals) >= -1e-14), f"non-monotone finite bracket: {tag}"
    assert vals[0] <= vals.min() + 1e-14 and vals[0] > TARGET
    grid[tag] = {"min": float(vals.min()), "max": float(vals.max()),
                 "argmin_rho": float(rhos[int(np.argmin(vals))]), "monotone": True}
assert fin["rho0_nl"] > TARGET and fin["rho0_all"] > TARGET and fin["rho0_all_flag5"] > TARGET
checks.append(("C94", "Finite-error no-go: no uniform rho in [0,1] reaches 0.1% at published sigma_i",
               f"101-point scan monotone, min at rho=0; NL {fin['rho0_nl']/TARGET:.2f}x, "
               f"all {fin['rho0_all']/TARGET:.2f}x, all+FLAGx5 {fin['rho0_all_flag5']/TARGET:.2f}x target", "pass"))

# C95 entry-multiplicity requirement at rho=0
info0_nl = sum(counts[c] / spreads[c] ** 2 for c in NL)
info0_all = sum(counts[c] / spreads[c] ** 2 for c in CATS)
info0_flag5 = sum(counts[c] / spreads[c] ** 2 for c in NL) + 5.0 / spreads["lattice"] ** 2
floor0_nl = info0_nl ** -0.5
floor0_all = info0_all ** -0.5
floor0_flag5 = info0_flag5 ** -0.5
mult_floor = {"nl": (floor0_nl / TARGET) ** 2, "all": (floor0_all / TARGET) ** 2,
              "all_flag5": (floor0_flag5 / TARGET) ** 2}
mult_fin = {"nl": (fin["rho0_nl"] / TARGET) ** 2, "all": (fin["rho0_all"] / TARGET) ** 2,
            "all_flag5": (fin["rho0_all_flag5"] / TARGET) ** 2}
# single-family enlargement: add entries only in one non-lattice family at rho=0
Tinfo = TARGET ** -2
single_floor = {}; single_fin = {}
info0_fin_nl = info_finite(0.0, NL)
for c in NL:
    ic_floor = counts[c] / spreads[c] ** 2
    single_floor[c] = 1.0 + (Tinfo - info0_nl) / ic_floor
    single_fin[c] = 1.0 + (Tinfo - info0_fin_nl) / block_info_finite(0.0, c, False)
best_floor = min(single_floor, key=single_floor.get)
best_fin = min(single_fin, key=single_fin.get)
# verify k^-1/2 scaling explicitly
for tag, s0, k in [("nl", fin["rho0_nl"], mult_fin["nl"]), ("all", fin["rho0_all"], mult_fin["all"]),
                   ("all_flag5", fin["rho0_all_flag5"], mult_fin["all_flag5"])]:
    assert abs((s0 / np.sqrt(k)) / TARGET - 1.0) < 1e-10
assert abs(mult_floor["nl"] - 5.615) < 0.01 and abs(mult_fin["nl"] - 17.62) < 0.02
assert abs(single_floor["QQbar"] - 18.93) < 0.05 and abs(single_floor["jets"] - 58.0) < 0.1
checks.append(("C95", "Entry-multiplicity requirement at rho=0 (sigma ~ k^-1/2)",
               f"uniform: floor NL {mult_floor['nl']:.2f}x, all {mult_floor['all']:.2f}x, "
               f"all+FLAGx5 {mult_floor['all_flag5']:.2f}x; finite {mult_fin['nl']:.1f}x, "
               f"{mult_fin['all']:.1f}x, {mult_fin['all_flag5']:.1f}x; single-family floor: best "
               f"{best_floor} {single_floor[best_floor]:.1f}x, jets {single_floor['jets']:.1f}x", "pass"))

# C96 family-specific rho_c in [0,1]: minimum is the all-zero vertex
rng = np.random.default_rng(20261223)
def sigma_family(rhos):
    tot = 0.0
    for c in NL:
        s = spreads[c]; n = counts[c]; rho = rhos[c]
        tot += n / (s ** 2 * (1.0 + (n - 1) * rho))
    return tot ** -0.5
zero = {c: 0.0 for c in NL}
s_zero = sigma_family(zero)
min_rand = np.inf
for _ in range(2000):
    rr = {c: float(rng.uniform(0.0, 1.0)) for c in NL}
    min_rand = min(min_rand, sigma_family(rr))
assert min_rand >= s_zero - 1e-12
checks.append(("C96", "Family-specific rho_c in [0,1]: no-go over the hypercube; minimum at all rho_c=0",
               f"2000 random vectors >= all-zero {s_zero/A0*100:.3f}%; min random {min_rand/A0*100:.3f}%", "pass"))
family_rhoc = {"all_zero_pct": s_zero / A0 * 100, "min_random_pct": min_rand / A0 * 100, "n_random": 2000}

out = {
    "spreads": spreads,
    "counts": counts,
    "sigma": fin,
    "pct": {k: 100 * v / A0 for k, v in fin.items()},
    "factors_above_target": {k: v / TARGET for k, v in fin.items()},
    "rho_scan": grid,
    "multiplicity_floor": mult_floor,
    "multiplicity_finite": mult_fin,
    "single_family_multiplicity_floor": single_floor,
    "single_family_multiplicity_finite": single_fin,
    "family_rhoc": family_rhoc,
    "checks": checks,
    "all_pass": True,
}
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
for cid, what, obs, res in checks:
    print(f"{cid}  {what}\n      {obs}  [{res}]")
print("finite_spread_equicorr: all checks passed")
