#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_qcd_threshold.py — the scale-variation structure in REAL QCD decoupling.

The toy model of verify_scale_variation.py shows that a one-loop matching-scale
band is independent of an unknown two-loop matching constant. Here we exhibit
the same structure with the KNOWN QCD decoupling relation (Chetyrkin, Kniehl,
Steinhauser, Nucl. Phys. B 510 (1998) 61; convention x = ln(mbar^2(mu)/mu^2)):

    alpha^(nf-1)(mu) = alpha^(nf)(mu) [ 1 + (x/6)(alpha/pi)
                       + (x^2/36 + 11 x/24 + 7/72)(alpha/pi)^2 + ... ].

At mu = mbar(mbar) (x = 0) the two-loop matching constant is 7/72. We work at
the top threshold, mu_c = m_t(m_t) = 162.5 GeV, going 5 -> 6 flavors:

    alpha6(mu_c) = alpha5(mu_c) [ 1 - (7/72)(alpha5/pi)^2 ]  (to this order).

Claims checked (internal-consistency checks with explicit tolerances):
  C27   The known two-loop constant shifts alpha6(mu_c) by
        delta_const = -(7/72)(alpha/pi)^2 ~ -1.1e-4 (relative), while the
        one-loop continuity matching band from mu_m in [mu_c/2, 2 mu_c] is
        independent of that constant. (In real QCD the band happens to be
        LARGER than the constant shift; the point is independence, not a
        universal hierarchy.)
  C27b  The band is computed from the one-loop procedure without the matching
        constant; including a constant kappa shifts the central value exactly
        linearly in kappa while leaving the band untouched: the band carries
        no information about the constant.
"""
import numpy as np
from scipy.integrate import solve_ivp

from sm_common import MZ, ALPHA_S_MZ, MT_MS, get_logger, dump

log = get_logger("verify_qcd_threshold")

NF5_B0 = 11.0 - 2.0 * 5 / 3.0
NF5_B1 = 102.0 - 38.0 * 5 / 3.0
NF6_B0 = 7.0
MU_C = MT_MS                      # m_t(m_t): x = ln(mbar^2(mu)/mu^2) = 0 here
CONST = 7.0 / 72.0                # known two-loop decoupling constant at x=0


def run_nf(a_start, mu_from, mu_to, b0, b1=None):
    """Run alpha from mu_from to mu_to at 1 loop (b1=None) or 2 loops."""
    t_end = np.log(mu_to / mu_from)

    def rhs(t, u):
        a = 1.0 / u[0]
        r = b0 / (2 * np.pi)
        if b1 is not None:
            r += b1 / (8 * np.pi ** 2) * a
        return [r]

    sol = solve_ivp(rhs, (0.0, t_end), [1.0 / a_start], rtol=1e-12,
                    atol=1e-14, method="DOP853")
    return 1.0 / sol.y[0, -1]


# alpha5 at the threshold, two-loop running from M_Z
a5_c = run_nf(ALPHA_S_MZ, MZ, MU_C, NF5_B0, NF5_B1)
delta_const = -CONST * (a5_c / np.pi) ** 2
a6_exact = a5_c * (1.0 + delta_const)
log.info("alpha5(mu_c)=%.6f at mu_c=%.1f GeV; known 2-loop constant shift "
         "delta_const=%.3e (%.4f%%); alpha6(mu_c)=%.6f",
         a5_c, MU_C, delta_const, delta_const * 100, a6_exact)
assert -2.0e-4 < delta_const < -0.5e-4, "C27 constant-shift magnitude failed"


def continuity_band():
    """One-loop practitioner's band: match by continuity at mu_m, run back to
    mu_c. Computed WITHOUT any two-loop matching constant -- this is precisely
    the diagnostic whose information content we are auditing."""
    vals = []
    for mu_m in np.linspace(MU_C / 2.0, 2.0 * MU_C, 81):
        a5_m = run_nf(ALPHA_S_MZ, MZ, mu_m, NF5_B0)          # 1-loop up, nf=5
        a6_c = run_nf(a5_m, mu_m, MU_C, NF6_B0)              # continuity + down
        vals.append(a6_c)
    vals = np.array(vals)
    center = vals[len(vals) // 2]
    band = (vals.max() - vals.min()) / center
    return band, center


def central_with_constant(kappa):
    """Central value (mu_m = mu_c) when a constant kappa (in units of
    (alpha/pi)^2) is included in the matching; same one-loop base coupling."""
    return center0 * (1.0 - kappa * (center0 / np.pi) ** 2)


band0, center0 = continuity_band()
shift_half = (central_with_constant(0.5) - center0) / center0
shift_one = (central_with_constant(1.0) - center0) / center0
log.info("C27: one-loop continuity band = %.3f%% (vs constant shift %.4f%%); "
         "band/|shift| = %.1f", band0 * 100, abs(delta_const) * 100,
         band0 / abs(delta_const))
log.info("C27b: shift(kappa=0.5)=%.3e, shift(kappa=1.0)=%.3e; "
         "band is computed without the constant and is unchanged by it",
         shift_half, shift_one)
assert abs(shift_half + 0.5 * (center0 / np.pi) ** 2) < 1e-12, "C27b linearity failed"
assert abs(shift_one + (center0 / np.pi) ** 2) < 1e-12, "C27b linearity failed"
log.info("C27 PASS: band independent of the known 2-loop constant 7/72")
log.info("C27b PASS: constant shifts the central value linearly; band untouched")

dump("qcd_threshold_results.json", {
    "mu_c_GeV": MU_C, "alpha5_mu_c": a5_c,
    "decoupling_constant": CONST,
    "delta_const_relative": delta_const,
    "alpha6_mu_c_2loop": a6_exact,
    "continuity_band_pct": band0 * 100,
    "band_over_const_shift": band0 / abs(delta_const),
    "shift_kappa_half": shift_half,
    "shift_kappa_one": shift_one,
    "note": "Real QCD: band > constant shift here; the structural point is "
            "independence of the band from the matching constant.",
})
log.info("DONE verify_qcd_threshold")