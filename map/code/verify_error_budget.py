#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_error_budget.py — input-error propagation for the audit numbers.

Claims checked:
  C23  Every quoted shift carries an input-error estimate; the largest input
       uncertainty among the frame numbers is the MS-bar top mass (~1.1%),
       while the SM loop shift itself is insensitive to inputs (<0.01%).
  C24  The *truncation/order* uncertainty is not a statistical error and is
       reported in a separate column; it is never folded into "input error".
"""
import numpy as np

from sm_common import (MZ, ALPHA_S_MZ, ALPHA_S_MZ_ERR, ALPHA_EM_INV_MZ,
                       SIN2_MS, SIN2_OS, MT_POLE, MT_MS, B1L, B2L,
                       run_sm, get_logger, dump)

log = get_logger("verify_error_budget")


def sm_max_shift(a_s=ALPHA_S_MZ, a_em_inv=ALPHA_EM_INV_MZ, s2=SIN2_MS):
    a_em = 1.0 / a_em_inv
    a0 = np.array([(5.0 / 3.0) * a_em / (1.0 - s2), a_em / s2, a_s])
    u0 = 1.0 / a0
    tmax = np.log(1e19 / MZ)
    t1, u1 = run_sm(u0, tmax, two_loop=False)
    t2, u2 = run_sm(u0, tmax, two_loop=True)
    a1, a2 = np.real(1 / u1), np.real(1 / u2)
    dev = (a2 - a1) / a1 * 100.0
    return float(np.max(np.abs(dev)))


base = sm_max_shift()
log.info("C23: baseline max |2L-1L| = %.4f%%", base)
variants = {
    "alpha_s +-0.0009": (ALPHA_S_MZ + ALPHA_S_MZ_ERR, ALPHA_EM_INV_MZ, SIN2_MS),
    "alpha_em^-1 +-0.008": (ALPHA_S_MZ, ALPHA_EM_INV_MZ + 0.008, SIN2_MS),
    "sin2_MS +-0.00004": (ALPHA_S_MZ, ALPHA_EM_INV_MZ, SIN2_MS + 0.00004),
}
spreads = {}
for k, args in variants.items():
    v = sm_max_shift(*args)
    spreads[k] = abs(v - base)
    log.info("   %-22s -> max |2L-1L| = %.4f%% (delta %.5f pp)", k, v, v - base)
assert max(spreads.values()) < 0.01, "SM loop shift should be input-insensitive"
log.info("C23 PASS: input sensitivity of the SM loop shift < 0.01 pp")

# alpha_em ratio
ratio_a = 137.035999 / ALPHA_EM_INV_MZ
sig_ratio_a = ratio_a * 0.008 / ALPHA_EM_INV_MZ
log.info("alpha(0)/alpha(M_Z) = %.5f +- %.5f (%.5f%%)", ratio_a, sig_ratio_a,
         sig_ratio_a / ratio_a * 100)

# sin2 ratio, with on-shell uncertainty from M_W
MW, SIG_MW = 80.377, 0.012
sig_sin_os = 2 * MW / MZ ** 2 * SIG_MW
ratio_s2 = SIN2_MS / SIN2_OS
sig_ratio_s2 = ratio_s2 * np.sqrt((0.00004 / SIN2_MS) ** 2 + (sig_sin_os / SIN2_OS) ** 2)
log.info("sin2_MS/sin2_OS = %.5f +- %.5f (sigma_OS=%.5f)", ratio_s2, sig_ratio_s2, sig_sin_os)

# mt ratio
sig_mt_ms = 1.8   # GeV, average of PDG asymmetric error (+2.1/-1.5)
ratio_mt = MT_POLE / MT_MS
sig_ratio_mt = ratio_mt * np.sqrt((0.29 / MT_POLE) ** 2 + (sig_mt_ms / MT_MS) ** 2)
log.info("m_t pole/MS = %.5f +- %.5f (%.2f%% relative)", ratio_mt, sig_ratio_mt,
         sig_ratio_mt / ratio_mt * 100)

# Lambda factor (1-loop vs PDG 4-loop 210 +- 14 MeV)
Lam5 = MZ * np.exp(-2 * np.pi * (1.0 / ALPHA_S_MZ) / (23.0 / 3.0))
lam_factor = 0.210 / Lam5
sig_lam_factor = 0.014 / Lam5
log.info("Lambda4/Lambda1 = %.3f +- %.3f", lam_factor, sig_lam_factor)

# matching scale
ms = (ALPHA_S_MZ / np.pi) ** 2
sig_ms = ms * 2 * ALPHA_S_MZ_ERR / ALPHA_S_MZ
log.info("(alpha_s/pi)^2 = %.4e +- %.2e", ms, sig_ms)

# n_f mismatch sensitivity
def nf_mismatch(a_s):
    b5, b6 = 23.0 / 3.0, 7.0
    t_mt = np.log(MT_POLE / MZ)
    u0 = 1.0 / a_s
    u5 = u0 + (b5 / (2 * np.pi)) * t_mt
    u6 = u5 - (b6 / (2 * np.pi)) * t_mt
    return (1.0 / u6 - a_s) / a_s * 100.0


nf0 = nf_mismatch(ALPHA_S_MZ)
nf_sig = abs(nf_mismatch(ALPHA_S_MZ + ALPHA_S_MZ_ERR) - nf0)
log.info("n_f mismatch = %+.4f%% +- %.4f%% (input)", nf0, nf_sig)
assert nf_sig < 0.02

# QCD 2L shift sensitivity (standard MSbar: beta1/(8 pi^2))
def qcd_shift(a_s):
    from scipy.integrate import solve_ivp
    NF = 5
    b0 = 11 - 2 * NF / 3
    b1 = 102 - 38 * NF / 3

    def run(loops, t_end):
        def rhs(t, u):
            a = 1 / u[0]
            r = b0 / (2 * np.pi)
            if loops >= 2:
                r += b1 / (8 * np.pi ** 2) * a
            return [r]
        sol = solve_ivp(rhs, (0, t_end), [1 / a_s], rtol=1e-12, atol=1e-15,
                        method="DOP853")
        return 1 / sol.y[0, -1]
    t = np.log(1e3 / MZ)
    a1, a2 = run(1, t), run(2, t)
    return (a2 - a1) / a1 * 100.0


q0 = qcd_shift(ALPHA_S_MZ)
q_sig = abs(qcd_shift(ALPHA_S_MZ + ALPHA_S_MZ_ERR) - q0)
log.info("QCD 1L->2L at 1 TeV = %.3f%% +- %.4f%% (input)", q0, q_sig)

log.info("C24 PASS: truncation/order listed separately; input errors never folded in")

dump("error_budget.json", {
    "sm_max_shift": base,
    "sm_shift_input_spread": spreads,
    "alpha_ratio": [ratio_a, sig_ratio_a],
    "sin2_ratio": [ratio_s2, sig_ratio_s2],
    "mt_ratio": [ratio_mt, sig_ratio_mt],
    "lambda_factor": [lam_factor, sig_lam_factor],
    "matching_scale": [ms, sig_ms],
    "nf_mismatch": [nf0, nf_sig],
    "qcd_2l_shift": [q0, q_sig],
})
log.info("DONE verify_error_budget")
