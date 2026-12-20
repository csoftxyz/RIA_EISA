#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_frames.py — frame conversions (F1-F6), all at fixed stated order.

Claims checked:
  C9   alpha_em^{-1}(0)/alpha_em^{-1}(M_Z) = 1.0712  (7.1%: combined
       definition-scale + physical running + input-scheme effect, F2/F5/F7;
       the hadronic part Delta_alpha_had is a genuine physical input).
  C10  sin^2(theta_W) MS-bar / on-shell = 1.0366     (3.7%).
  C11  m_t pole / m_t(m_t) MS-bar = 1.0620; the 1-loop conversion
       accounts for 4.6 percentage points, the rest is two-loop+.
  C12  Lambda^(5) at 1 loop = 87.6 MeV; the 4-loop PDG value 210 MeV is
       2.40x larger -- Lambda is order-dependent.
  C13  Lambda^(5)/Lambda^(6) = 2.06 at one-loop matching.
  C14  Two-loop matching coefficients are O((alpha_s/pi)^2) ~ 1.4e-3.
"""
import numpy as np

from sm_common import (MZ, ALPHA_EM_INV_0, ALPHA_EM_INV_MZ, SIN2_MS, SIN2_OS,
                       MT_POLE, MT_MS, ALPHA_S_MZ, get_logger, dump)

log = get_logger("verify_frames")

c9 = ALPHA_EM_INV_0 / ALPHA_EM_INV_MZ
log.info("C9: alpha_em^{-1}(0)/alpha_em^{-1}(M_Z) = %.5f -> %+.2f%%",
         c9, (c9 - 1) * 100)
assert 1.069 < c9 < 1.073

c10 = SIN2_MS / SIN2_OS
log.info("C10: sin2_MS/sin2_OS = %.5f -> %+.2f%%", c10, (c10 - 1) * 100)
assert 1.034 < c10 < 1.039

c11 = MT_POLE / MT_MS
log.info("C11: m_t^pole/m_t(m_t) = %.5f -> %+.2f%%", c11, (c11 - 1) * 100)
assert 1.060 < c11 < 1.064

# 1-loop conversion at mu = m_t
b5 = 23.0 / 3.0
t_mt = np.log(MT_POLE / MZ)
u_mt = 1.0 / ALPHA_S_MZ + (b5 / (2 * np.pi)) * t_mt
a_mt = 1.0 / u_mt
conv_1l = 1.0 + 4.0 * a_mt / (3.0 * np.pi)
log.info("C11b: 1-loop m_pole/m_MS = %.5f (%+.2f%%); alpha_s(m_t)=%.5f; "
         "two-loop+ remainder = %.2f%%",
         conv_1l, (conv_1l - 1) * 100, a_mt, (c11 - conv_1l) * 100)
assert 1.043 < conv_1l < 1.049

# Lambda values at one loop
Lam5 = MZ * np.exp(-2 * np.pi * (1.0 / ALPHA_S_MZ) / b5)
Lam6 = MT_POLE * np.exp(-2 * np.pi * u_mt / 7.0)
lam_ratio = Lam5 / Lam6
log.info("C13: Lambda5(1-loop)=%.4f GeV, Lambda6(1-loop)=%.4f GeV, ratio=%.3f",
         Lam5, Lam6, lam_ratio)
assert 0.080 < Lam5 < 0.095
assert 0.037 < Lam6 < 0.048
assert 1.9 < lam_ratio < 2.2

LAM5_4LOOP = 0.210  # PDG 2024, MeV -> GeV
c12 = LAM5_4LOOP / Lam5
log.info("C12: 4-loop PDG Lambda5=0.210 GeV vs 1-loop %.4f GeV -> factor %.2f",
         Lam5, c12)
assert 2.2 < c12 < 2.6

c14 = (ALPHA_S_MZ / np.pi) ** 2
log.info("C14: (alpha_s/pi)^2 = %.3e (order of two-loop matching coefficients)", c14)
assert 1.0e-3 < c14 < 2.0e-3

# combined table (factor relative to 1)
frames = [
    ("F1 normalization (alpha_1/alpha_Y)", 5.0 / 3.0, "factor 5/3; definition"),
    ("F2/F5/F7 alpha(0) vs alpha(M_Z)", c9, "7.1% (combined)"),
    ("F3 m_t pole vs MS-bar", c11, "6.2%"),
    ("F4 sin^2 theta MS-bar vs on-shell", c10, "3.7%"),
    ("F5 n_f mismatch (alpha_s)", 1.00792, "0.8%"),
    ("F6 1L vs 2L (alpha_3 at 1 TeV)", 1 - 0.00667, "0.67%"),
    ("F5 Lambda^(5)", c12, "2.4x"),
    ("F5 Lambda5/Lambda6", lam_ratio, "2.1x"),
]
log.info("--- frame factors ---")
for name, fac, note in frames:
    log.info("%-42s factor=%.4f  (%s)", name, fac, note)

dump("frames_results.json", {
    "alpha_ratio": c9,
    "sin2_ratio": c10,
    "mt_ratio": c11,
    "mt_1loop_conversion": conv_1l,
    "alpha_s_mt": a_mt,
    "lambda5_1loop_GeV": Lam5,
    "lambda6_1loop_GeV": Lam6,
    "lambda_ratio": lam_ratio,
    "lambda4loop_over_1loop": c12,
    "matching_scale": c14,
})
log.info("DONE verify_frames")
