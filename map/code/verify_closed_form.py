#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_closed_form.py — accuracy of the closed-form two-loop approximation
documented in A-analytic-continuation.md (Document S1).

Integrating the two-loop term along the ONE-LOOP trajectories gives the
closed form (u_i = 1/alpha_i, s_i = -b_i/(2 pi)):

    u_i^cf(t) = u_i(0) + s_i t
                - (1/(8 pi^2)) sum_j (B_ij / s_j) ln(1 + s_j t / u_j(0)).

C28: its relative error in alpha against the full two-loop numerical
solution is <= 0.012% up to 10^19 GeV (shape-test frame: n_f=6, no
thresholds). This is a TRUNCATION statement about an analytic formula,
distinct from the GEOMETRIC statement C16 (two-loop trajectory vs the
one-loop circle, 2.28% of the radius).
"""
import numpy as np

from sm_common import MZ, B1L, B2L, sm_alpha0, run_sm, get_logger, dump

log = get_logger("verify_closed_form")

u0 = 1.0 / sm_alpha0()
s = -B1L / (2 * np.pi)
tmax = np.log(1e19 / MZ)
t, u2 = run_sm(u0, tmax, two_loop=True, npts=2000)

L = np.log(1 + s[:, None] * t[None, :] / u0[:, None]) / s[:, None]
ucf = u0[:, None] + s[:, None] * t[None, :] - (B2L @ L) / (8 * np.pi ** 2)
a2, acf = 1.0 / u2.real, 1.0 / ucf
rel = np.abs(acf - a2) / a2
for i in range(3):
    log.info("coupling %d: max relative error = %.4e (%.5f%%) at tau=%.2f",
             i + 1, rel[i].max(), rel[i].max() * 100, t[np.argmax(rel[i])])
overall = float(rel.max())
log.info("C28 overall max relative error = %.5f%% (claim <= 0.012%%)", overall * 100)
assert overall < 1.2e-4, "C28 failed: closed-form accuracy worse than 0.012%"
log.info("C28 PASS: closed-form two-loop approximation accurate to <= 0.012%%")

dump("closed_form_results.json", {
    "tmax": tmax, "max_rel_err_per_coupling": rel.max(axis=1).tolist(),
    "overall_max_rel_err": overall,
    "formula": "u_i^cf(t)=u_i(0)+s_i t-(1/8pi^2) sum_j (B_ij/s_j) ln(1+s_j t/u_j(0))",
})
log.info("DONE verify_closed_form")