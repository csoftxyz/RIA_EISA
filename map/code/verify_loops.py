#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_loops.py — loop ladder for QCD (n_f=5), 1/2/3 loops, STANDARD MSbar.

Normalization (fixed in revision; see Methods of the paper):
    d alpha/dt = -beta0 alpha^2/(2 pi) - beta1 alpha^3/(8 pi^2)
                 - beta2 alpha^4/(32 pi^3) - ...
    beta0 = 11 - 2 n_f/3
    beta1 = 102 - 38 n_f/3
    beta2 = 2857/2 - 5033 n_f/18 + 325 n_f^2/54      (MSbar, alpha expansion)
Equivalently, with u = 1/alpha:
    du/dt = beta0/(2 pi) + beta1/(8 pi^2) alpha + beta2/(32 pi^3) alpha^2.

NOTE: the previous version of this script used the g^2-normalized coefficients
b1 = 102 - 38 n_f/3 with a 4 pi^2 denominator and b2 = 2857 - 5033 n_f/9 +
325 n_f^2/27 with an 8 pi^3 denominator, which doubled the two-loop term and
multiplied the three-loop term by 8. That inconsistency is corrected here; the
SM two-loop equations in sm_common.py already used the standard convention.

Claims checked (internal-consistency / regression checks with explicit
tolerances; inputs: alpha_s(M_Z)=0.1180, PDG):
  C6  1L -> 2L shifts alpha_s(1 TeV) by about -1.0%.
  C7  2L -> 3L shifts it by about -0.04%.
  C8  The per-order suppression is ~ alpha/pi x O(1): local rate ratios at
      M_Z are about 4.7% (2L/1L) and 4.4% (3L/2L), vs alpha/pi = 3.8%.
"""
import numpy as np
from scipy.integrate import solve_ivp

from sm_common import MZ, ALPHA_S_MZ, get_logger, dump

log = get_logger("verify_loops")

NF = 5
beta0 = 11.0 - 2.0 * NF / 3.0
beta1 = 102.0 - 38.0 * NF / 3.0
beta2 = 2857.0 / 2.0 - 5033.0 * NF / 18.0 + 325.0 * NF ** 2 / 54.0
log.info("QCD n_f=%d (standard MSbar): beta0=%.4f beta1=%.4f beta2=%.4f",
         NF, beta0, beta1, beta2)


def run(loops, t_end):
    def rhs(t, u):
        a = 1.0 / u[0]
        r = beta0 / (2 * np.pi)
        if loops >= 2:
            r += beta1 / (8 * np.pi ** 2) * a
        if loops >= 3:
            r += beta2 / (32 * np.pi ** 3) * a ** 2
        return [r]

    sol = solve_ivp(rhs, (0.0, t_end), [1.0 / ALPHA_S_MZ], rtol=1e-12,
                    atol=1e-14, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return 1.0 / sol.y[0, -1]


rows = []
for mu in [1e3, 1e6, 1e16]:
    t = np.log(mu / MZ)
    a1, a2, a3 = run(1, t), run(2, t), run(3, t)
    d21 = (a2 - a1) / a1 * 100.0
    d32 = (a3 - a2) / a2 * 100.0
    ratio = d32 / d21
    rows.append((mu, a1, a2, a3, d21, d32, ratio))
    log.info("mu=%.0e GeV  a1L=%.6f a2L=%.6f a3L=%.6f  "
             "1L->2L=%+.3f%%  2L->3L=%+.3f%%  ratio=%.3f",
             mu, a1, a2, a3, d21, d32, ratio)

d21_1tev = rows[0][4]
d32_1tev = rows[0][5]
assert -1.2 < d21_1tev < -0.9, "C6 failed"
assert -0.06 < d32_1tev < -0.02, "C7 failed"
assert 0.02 < rows[0][6] < 0.06, "C8 failed"
log.info("C6 PASS: 1L->2L at 1 TeV = %.3f%%", d21_1tev)
log.info("C7 PASS: 2L->3L at 1 TeV = %.3f%%", d32_1tev)
log.info("C8 PASS: ratio = %.3f (suppression ~ alpha/pi x O(1))", rows[0][6])

# per-order rate ratio at M_Z (local, not integrated)
a = ALPHA_S_MZ
local21 = (beta1 / (8 * np.pi ** 2) * a) / (beta0 / (2 * np.pi))
local32 = (beta2 / (32 * np.pi ** 3) * a ** 2) / (beta1 / (8 * np.pi ** 2) * a)
log.info("local rate ratios at M_Z: 2L/1L=%.4f  3L/2L=%.4f  alpha/pi=%.4f",
         local21, local32, a / np.pi)
assert 0.040 < local21 < 0.055
assert 0.035 < local32 < 0.050

dump("loops_results.json", {
    "normalization": "standard MSbar: beta1/(8 pi^2), beta2/(32 pi^3)",
    "beta0": beta0, "beta1": beta1, "beta2": beta2,
    "rows": [{"mu": r[0], "a1": r[1], "a2": r[2], "a3": r[3],
              "d21_pct": r[4], "d32_pct": r[5], "ratio": r[6]} for r in rows],
    "local21": local21, "local32": local32,
})
log.info("DONE verify_loops")