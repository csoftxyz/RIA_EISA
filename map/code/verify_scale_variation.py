#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_scale_variation.py — a toy threshold-matching model showing that
variation of the matching scale is not a reliable error estimate.

Setup: 6-flavor coupling at M6=1 TeV, 5-flavor coupling at M_Z=91.1876 GeV.
Matching at mu_m: alpha_5 = alpha_6 + c * alpha_6^2   ("two-loop" toy)
                   alpha_5 = alpha_6                  ("one-loop" toy)

Claims checked:
  C21  Variation of mu_m by a factor 2 (one-loop matching) produces a band
       that is smaller than the actual 2-loop matching shift.
  C22  The 2-loop-matching result is stable to O(alpha^3) under mu_m variation.
"""
import numpy as np

from sm_common import MZ, get_logger, dump

log = get_logger("verify_scale_variation")

b5 = 23.0 / 3.0
b6 = 7.0
M6 = 1000.0
ALPHA6 = 0.0800          # toy boundary condition at 1 TeV
C2 = 0.5                 # toy two-loop matching coefficient


def run(alpha, b, mu_from, mu_to):
    """one-loop running: 1/a(mu_to) = 1/a(mu_from) + (b/2pi) ln(mu_to/mu_from)"""
    u = 1.0 / alpha + (b / (2 * np.pi)) * np.log(mu_to / mu_from)
    return 1.0 / u


K = (b6 - b5) / (2 * np.pi)   # log term required by RG consistency


def predict(mu_m, two_loop):
    a6 = run(ALPHA6, b6, M6, mu_m)
    if two_loop:
        # O(alpha^2) matching including the log that cancels the running mismatch
        a5 = a6 + a6 ** 2 * (C2 + K * np.log(mu_m / M6))
    else:
        a5 = a6
    return run(a5, b5, mu_m, MZ)


# two-loop result at central matching scale
mu_c = 1000.0
a_2L_c = predict(mu_c, True)
a_1L_c = predict(mu_c, False)
true_shift = (a_2L_c - a_1L_c) / a_1L_c * 100.0
log.info("C21: central matching m_t: alpha(M_Z) 1-loop-match=%.6f, "
         "2-loop-match=%.6f, shift=%+.3f%%", a_1L_c, a_2L_c, true_shift)

# scale variation band at one-loop matching
mu_lo, mu_hi = mu_c / 2, mu_c * 2
a_lo = predict(mu_lo, False)
a_hi = predict(mu_hi, False)
band = abs(a_hi - a_lo) / a_lo * 100.0
log.info("C21: one-loop matching scale band [mu/2, 2mu] = %.4f%% "
         "(alpha_lo=%.6f, alpha_hi=%.6f)", band, a_lo, a_hi)
log.info("C21: true two-loop shift / scale band = %.2f", abs(true_shift) / band)
assert abs(true_shift) > band, "scale band should underestimate in this toy"
log.info("C21 PASS: scale band (%.4f%%) underestimates 2-loop shift (%.3f%%)",
         band, abs(true_shift))

# two-loop matching: residual mu dependence
a2_lo = predict(mu_lo, True)
a2_hi = predict(mu_hi, True)
band2 = abs(a2_hi - a2_lo) / a2_lo * 100.0
log.info("C22: two-loop matching residual band = %.4f%% (suppressed)", band2)
assert band2 < band
log.info("C22 PASS")

# the scale band does not know C2: it is the same for any matching coefficient
log.info("C21b: sweep over the toy matching coefficient C2 (band stays %.4f%%):", band)
ratios = []
for c2 in [0.05, 0.1, 0.2, 0.5, 1.0]:
    C2 = c2
    a_lo2, a_hi2 = predict(mu_lo, False), predict(mu_hi, False)
    sh = (predict(mu_c, True) - predict(mu_c, False)) / predict(mu_c, False) * 100.0
    ratios.append({"C2": c2, "shift_pct": sh, "ratio_shift_over_band": abs(sh) / band})
    log.info("   C2=%.2f -> 2-loop shift %+.3f%%, shift/band=%.2f", c2, sh, abs(sh) / band)
assert ratios[0]["ratio_shift_over_band"] < 1 < ratios[-1]["ratio_shift_over_band"]
log.info("C21b PASS: ratio crosses 1; scale band is not a bound on the unknown matching")

# crossover value: shift(C2) is linear in C2, so C2* = band / slope
slope = ratios[1]["shift_pct"] / ratios[1]["C2"]      # % per unit C2
C2_star = band / slope
log.info("C21c: crossover C2* = %.3f (band = shift); for C2 > C2* the band underestimates",
         C2_star)
assert 0.13 < C2_star < 0.17
log.info("C21c PASS")

# three-loop toy: add c3 * a^3, check residual -> O(a^4)
C2 = 0.5   # reset after the sweep
C3 = 1.0
def predict3(mu_m):
    a6 = run(ALPHA6, b6, M6, mu_m)
    a5 = a6 + a6 ** 2 * (C2 + K * np.log(mu_m / M6)) + C3 * a6 ** 3
    return run(a5, b5, mu_m, MZ)

a3_lo, a3_hi = predict3(mu_lo), predict3(mu_hi)
band3 = abs(a3_hi - a3_lo) / a3_lo * 100.0
log.info("C22b: adding toy 3-loop matching (c3=%.1f): residual band = %.5f%%", C3, band3)
assert band3 < band2

dump("scale_variation_results.json", {
    "sweep": ratios,
    "C2_star": C2_star,
    "true_two_loop_shift_pct": true_shift,
    "one_loop_scale_band_pct": band,
    "two_loop_scale_band_pct": band2,
    "three_loop_scale_band_pct": band3,
    "ratio_shift_over_band": abs(true_shift) / band,
})
log.info("DONE verify_scale_variation")
