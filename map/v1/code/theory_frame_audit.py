#!/usr/bin/env python3
"""
theory_frame_audit.py -- two theory-side audits behind the convention floor:

(A) Toy threshold matching (scale-variation blindness):
    6-flavour coupling at M6=1 TeV, 5-flavour at M_Z; matching at mu_m:
      one-loop:  alpha_5 = alpha_6
      two-loop:  alpha_5 = alpha_6 + alpha_6^2 [C2 + K ln(mu_m/M6)]
    The one-loop mu_m band over [mu_c/2, 2 mu_c] is computed without C2 and is
    therefore independent of C2 by construction.  The actual two-loop shift is
    linear in C2; the ratio shift/band crosses 1 at C2*.

(B) Real QCD decoupling at the top threshold (nf 5 -> 6):
      alpha_6(mu_c) = alpha_5(mu_c) [1 - (11/72)(alpha_5/pi)^2]  at mu_c = mbar(mbar)
    with the known two-loop constant 11/72 (Chetyrkin, Kniehl, Steinhauser 1998).
    The one-loop continuity band over mu_m in [mu_c/2, 2 mu_c] is independent of
    the (known) constant kappa; the central value shifts exactly linearly in kappa.

(C) Frame-conversion ladder: standard RG/matching conversions of alpha_s and
    related couplings (nf mismatch, 1L->2L, 2L->3L, alpha(0)/alpha(MZ),
    sin^2 theta, m_t pole/MS, Lambda_5 1-loop vs 4-loop).

Checks C71-C76.  Writes outputs/theory_frame_audit.json and logs.
"""
import csv, json, os
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs", "theory_frame_audit.json")

MZ = 91.1876
ALPHA_S_MZ = 0.1180
ALPHA_S_MZ_ERR = 0.0009
ALPHA_EM_INV_0 = 137.035999084
ALPHA_EM_INV_MZ = 127.930
SIN2_MS = 0.23122
SIN2_OS = 0.22305
MT_POLE = 172.57
MT_MS = 162.5


def log(msg):
    print(msg, flush=True)


# ================= (A) toy threshold matching =================
b5, b6 = 23.0 / 3.0, 7.0
M6, C2_TOY = 1000.0, 0.5
ALPHA6 = 0.0800
K = (b6 - b5) / (2 * np.pi)


def run(alpha, b, mu_from, mu_to):
    return 1.0 / (1.0 / alpha + (b / (2 * np.pi)) * np.log(mu_to / mu_from))


def predict(mu_m, two_loop, C2=None):
    c2 = C2_TOY if C2 is None else C2
    a6 = run(ALPHA6, b6, M6, mu_m)
    if two_loop:
        a5 = a6 + a6 ** 2 * (c2 + K * np.log(mu_m / M6))
    else:
        a5 = a6
    return run(a5, b5, mu_m, MZ)


mu_c = 1000.0
mu_lo, mu_hi = mu_c / 2.0, mu_c * 2.0
a_1L_c = predict(mu_c, False)
a_2L_c = predict(mu_c, True)
true_shift = (a_2L_c - a_1L_c) / a_1L_c * 100.0
a_lo, a_hi = predict(mu_lo, False), predict(mu_hi, False)
band = abs(a_hi - a_lo) / a_lo * 100.0
ratio = abs(true_shift) / band
log("C71: one-loop scale band = %.4f%%, two-loop shift (C2=%.2f) = %+.4f%%, ratio = %.3f"
    % (band, C2_TOY, true_shift, ratio))
assert 1.5 < band < 1.6, "toy band"
assert 5.2 < true_shift < 5.4, "toy two-loop shift"
assert ratio > 3.0, "band must underestimate the shift in the toy"
log("C71 PASS: scale band (%.4f%%) underestimates the two-loop shift (%.3f%%)"
    % (band, abs(true_shift)))

sweep = []
for c2 in [0.05, 0.1, 0.2, 0.5, 1.0]:
    sh = (predict(mu_c, True, c2) - predict(mu_c, False)) / predict(mu_c, False) * 100.0
    sweep.append({"C2": c2, "shift_pct": sh, "ratio_shift_over_band": abs(sh) / band})
log("C72: sweep C2 -> shift/band: " + ", ".join("%.2f->%.3f" % (r["C2"], r["ratio_shift_over_band"]) for r in sweep))
assert sweep[0]["ratio_shift_over_band"] < 1.0 < sweep[-1]["ratio_shift_over_band"]
slope = sweep[1]["shift_pct"] / sweep[1]["C2"]
C2_star = band / slope
assert 0.13 < C2_star < 0.17, "crossover"
log("C72 PASS: band independent of C2 by construction; shift/band crosses 1 at C2* = %.3f" % C2_star)

a2_lo, a2_hi = predict(mu_lo, True), predict(mu_hi, True)
band2 = abs(a2_hi - a2_lo) / a2_lo * 100.0
C3 = 1.0
def predict3(mu_m):
    a6 = run(ALPHA6, b6, M6, mu_m)
    a5 = a6 + a6 ** 2 * (C2_TOY + K * np.log(mu_m / M6)) + C3 * a6 ** 3
    return run(a5, b5, mu_m, MZ)
a3_lo, a3_hi = predict3(mu_lo), predict3(mu_hi)
band3 = abs(a3_hi - a3_lo) / a3_lo * 100.0
assert band3 < band2 < band, "loop suppression"
log("C73: two-loop residual band = %.4f%%, three-loop = %.5f%% (one-loop %.4f%%)" % (band2, band3, band))
log("C73 PASS: residual scale band shrinks with matching order")

# ================= (B) real QCD decoupling =================
NF5_B0, NF5_B1, NF6_B0 = 23.0 / 3.0, 116.0 / 3.0, 7.0
MU_C = MT_MS
CONST = 11.0 / 72.0


def run_nf(a_start, mu_from, mu_to, b0, b1=None):
    t_end = np.log(mu_to / mu_from)
    def rhs(t, u):
        a = 1.0 / u[0]
        r = b0 / (2 * np.pi)
        if b1 is not None:
            r += b1 / (8 * np.pi ** 2) * a
        return [r]
    sol = solve_ivp(rhs, (0.0, t_end), [1.0 / a_start], rtol=1e-12, atol=1e-14, method="DOP853")
    return 1.0 / sol.y[0, -1]


a5_c = run_nf(ALPHA_S_MZ, MZ, MU_C, NF5_B0, NF5_B1)
delta_const = -CONST * (a5_c / np.pi) ** 2
a6_exact = a5_c * (1.0 + delta_const)


def continuity_band():
    vals = []
    for mu_m in np.linspace(MU_C / 2.0, 2.0 * MU_C, 81):
        a5_m = run_nf(ALPHA_S_MZ, MZ, mu_m, NF5_B0)   # one loop up
        a6_c = run_nf(a5_m, mu_m, MU_C, NF6_B0)        # continuity, one loop down
        vals.append(a6_c)
    vals = np.array(vals)
    center = vals[len(vals) // 2]
    return (vals.max() - vals.min()) / center, center


band_qcd, center0 = continuity_band()
band_over_shift = band_qcd / abs(delta_const)
assert -2.0e-4 < delta_const < -0.5e-4
assert 1.4 < band_qcd * 100 < 1.8
log("C74: QCD decoupling at mbar(mbar)=%.1f GeV: alpha5=%.6f, 2-loop constant shift %.4e (%.4f%%), "
    "1-loop continuity band %.3f%% (band/|shift|=%.0f)"
    % (MU_C, a5_c, delta_const, delta_const * 100, band_qcd * 100, band_over_shift))
log("C74 PASS: known two-loop constant is %.0fx smaller than the one-loop continuity band" % band_over_shift)

def central_with_constant(kappa):
    return center0 * (1.0 - kappa * (center0 / np.pi) ** 2)

shift_half = (central_with_constant(0.5) - center0) / center0
shift_one = (central_with_constant(1.0) - center0) / center0
assert abs(shift_half + 0.5 * (center0 / np.pi) ** 2) < 1e-12
assert abs(shift_one + (center0 / np.pi) ** 2) < 1e-12
log("C75: shift(kappa=0.5)=%.3e, shift(kappa=1)=%.3e; exact linearity; band computed without kappa"
    % (shift_half, shift_one))
log("C75 PASS: constant shifts the central value linearly in kappa; band untouched")

# ================= (C) frame-conversion ladder =================
nf_mismatch = (1.0 / (1.0 / ALPHA_S_MZ + (b5 / (2 * np.pi)) * np.log(MT_POLE / MZ)
                      - (b6 / (2 * np.pi)) * np.log(MT_POLE / MZ)) - ALPHA_S_MZ) / ALPHA_S_MZ * 100.0

NF = 5
beta0 = 11.0 - 2.0 * NF / 3.0
beta1 = 102.0 - 38.0 * NF / 3.0
beta2 = 2857.0 / 2.0 - 5033.0 * NF / 18.0 + 325.0 * NF ** 2 / 54.0

def run_qcd(loops, t_end, a_start=None):
    a0 = ALPHA_S_MZ if a_start is None else a_start
    def rhs(t, u):
        a = 1.0 / u[0]
        r = beta0 / (2 * np.pi)
        if loops >= 2:
            r += beta1 / (8 * np.pi ** 2) * a
        if loops >= 3:
            r += beta2 / (32 * np.pi ** 3) * a ** 2
        return [r]
    sol = solve_ivp(rhs, (0.0, t_end), [1.0 / a0], rtol=1e-12, atol=1e-14, method="DOP853")
    return 1.0 / sol.y[0, -1]

t1 = np.log(1000.0 / MZ)
q1, q2, q3 = run_qcd(1, t1), run_qcd(2, t1), run_qcd(3, t1)
d21 = (q2 - q1) / q1 * 100.0
d32 = (q3 - q2) / q2 * 100.0
# apples-to-apples: start from the same high-scale coupling alpha(1 TeV)=q2 and
# run DOWN to M_Z at one loop vs two loops
q_down_1 = run_qcd(1, -t1, a_start=q2)
q_down_2 = run_qcd(2, -t1, a_start=q2)
d21_down = (q_down_1 - q_down_2) / q_down_2 * 100.0
alpha_over_pi = ALPHA_S_MZ / np.pi
alpha_over_pi_sq = alpha_over_pi ** 2
# derivative sensitivity of the 1L->2L and 2L->3L shifts to the input alpha_s(M_Z)
eps = 1e-4
def d21_fn(a0):
    global ALPHA_S_MZ
    old = ALPHA_S_MZ; ALPHA_S_MZ = a0
    q1 = run_qcd(1, t1); q2 = run_qcd(2, t1)
    ALPHA_S_MZ = old
    return (q2 - q1) / q1 * 100.0
sens21 = abs(d21_fn(ALPHA_S_MZ + eps) - d21_fn(ALPHA_S_MZ - eps)) / (2 * eps) * ALPHA_S_MZ_ERR

alpha_em_ratio = ALPHA_EM_INV_0 / ALPHA_EM_INV_MZ
sin2_ratio = SIN2_MS / SIN2_OS
mt_ratio = MT_POLE / MT_MS
Lam5 = MZ * np.exp(-2 * np.pi * (1.0 / ALPHA_S_MZ) / b5)
Lam5_4loop = 0.210
Lam_ratio = Lam5_4loop / Lam5

assert 0.6 < abs(nf_mismatch) < 1.0
assert -1.2 < d21 < -0.9 and -0.06 < d32 < -0.02
assert 0.02 < d32 / d21 < 0.06
assert 1.069 < alpha_em_ratio < 1.073 and 1.034 < sin2_ratio < 1.039
assert 1.060 < mt_ratio < 1.064 and 2.2 < Lam_ratio < 2.6

log("C76: frame-conversion ladder: nf 6->5 at MZ %+.3f%% (input sens %.4f pp); 1L->2L at 1 TeV %+.3f%%; "
    "2L->3L %+.4f%%; step ratio %.3f vs alpha_s/pi %.4f; (alpha_s/pi)^2 %.4f%%"
    % (nf_mismatch, sens21, d21, d32, d32 / d21, alpha_over_pi, 100 * alpha_over_pi_sq))
log("C76: alpha(0)/alpha(MZ)=%.5f; sin2_MS/OS=%.5f; m_t pole/MS=%.5f; Lambda5(1L)=%.4f GeV vs 4L %.2f -> x%.2f"
    % (alpha_em_ratio, sin2_ratio, mt_ratio, Lam5, Lam5_4loop, Lam_ratio))
log("C76 PASS: standard frame conversions are 0.04-1.0% in alpha_s, and 3.7-7.1% in electroweak/definition frames")
log("C76b: 1L->2L mismatch propagated DOWN to M_Z from a common alpha(1 TeV): %+.3f%%" % d21_down)
assert -1.45 < d21_down < -1.30

# ---- entry-level perturbative-order census ----
rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv"))))
from collections import Counter
oc = Counter(r["order"] for r in rows)
n_nlo = sum(v for k, v in oc.items() if k.strip().upper() == "NLO")
n_nnlo = sum(v for k, v in oc.items() if "NNLO" in k and "N3LO" not in k)
n_n3lo = sum(v for k, v in oc.items() if "N3LO" in k)
n_unstated = oc.get("not stated", 0)
n_stated = len(rows) - n_unstated
assert len(rows) == 36 and n_nlo == 0
assert n_nnlo == 22 and n_n3lo == 7 and n_unstated == 7 and n_stated == 29
order_applicable = abs(d32)  # the only known higher-order step for NNLO entries
assert order_applicable < 0.1 * 0.55   # < 10% of the non-lattice plug-in floor
# Conservative bound: if an unstated-order entry were NLO, the 1L->2L mismatch
# (run down to M_Z) would be comparable to the floor; this is why the seven
# unstated orders are flagged as an open item rather than assumed away.
unstated_bound = abs(d21_down)
assert unstated_bound > 0.55
log("C77: entry orders: stated %d of 36 (NLO %d, NNLO(+LL) %d, N3LO %d); not stated %d; "
    "the 1L->2L conversion applies to none of the stated-order entries; largest applicable step "
    "(2L->3L) is %.3f%%, %.1f times smaller than the 0.55%% floor; if an unstated entry were NLO, "
    "its 1L->2L mismatch could reach %.3f%%" % (n_stated, n_nlo, n_nnlo, n_n3lo, n_unstated,
    order_applicable, 0.55 / order_applicable, unstated_bound))
log("C77 PASS: within the stated-order subset the floor is not a perturbative-order artifact; 7 unstated orders remain open")

results = {
    "toy": {
        "M6": M6, "C2_toy": C2_TOY, "alpha6_1TeV": ALPHA6,
        "one_loop_band_pct": band, "two_loop_shift_pct": true_shift, "ratio": ratio,
        "C2_star": C2_star, "sweep": sweep,
        "two_loop_band_pct": band2, "three_loop_band_pct": band3,
    },
    "qcd_decoupling": {
        "mu_c": MU_C, "alpha5_mu_c": a5_c, "const": CONST,
        "delta_const": delta_const, "delta_const_pct": 100 * delta_const,
        "one_loop_band_pct": 100 * band_qcd, "band_over_shift": band_over_shift,
        "shift_kappa_half": shift_half, "shift_kappa_one": shift_one,
    },
    "order_census": {"n_total": len(rows), "n_stated": n_stated, "n_nlo": n_nlo,
                     "n_nnlo_plus_ll": n_nnlo, "n_n3lo": n_n3lo, "n_not_stated": n_unstated,
                     "n_nnlo_16": oc.get("NNLO", 0),
                     "largest_applicable_step_pct": order_applicable,
                     "unstated_nlo_bound_pct": unstated_bound},
    "ladder": {
        "nf_6_to_5_at_MZ_pct": nf_mismatch, "nf_sens_pp": sens21,
        "d21_1TeV_pct": d21, "d32_1TeV_pct": d32, "step_ratio": d32 / d21,
        "d21_down_MZ_pct": d21_down,
        "alpha_s_over_pi": alpha_over_pi, "alpha_s_over_pi_sq": alpha_over_pi_sq,
        "alpha_em_ratio": alpha_em_ratio, "sin2_ratio": sin2_ratio,
        "mt_ratio": mt_ratio, "Lam5_1loop_GeV": Lam5, "Lam5_4loop_GeV": Lam5_4loop,
        "Lam_ratio": Lam_ratio,
    },
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(results, open(OUT, "w"), indent=2)
log("wrote " + os.path.relpath(OUT, ROOT))