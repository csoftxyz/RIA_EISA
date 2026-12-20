#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_running.py — SM gauge-coupling running: 1-loop vs 2-loop, n_f mismatch,
Landau pole and input-error propagation.

Claims checked (see VERIFICATION.md):
  C1  1-loop -> 2-loop relative shift is <= 1.2% for mu <= 1e19 GeV (n_f=6).
  C2  At 1 TeV the shift for alpha_3 is about -0.68%.
  C3  Using 6 flavors all the way down to M_Z shifts alpha_s(M_Z) by ~0.8%.
  C4  The 1-loop U(1)_Y Landau pole sits at t = 2*pi*u0/b1 = 90.4 e-folds.
  C5  The relative error on alpha_s from delta alpha_s(M_Z)=0.0009 shrinks
      as 1/u(t): 0.76% -> 0.58% (1 TeV) -> 0.13% (1e16 GeV).
"""
import numpy as np

from sm_common import (MZ, ALPHA_S_MZ, ALPHA_S_MZ_ERR, MT_POLE, B1L, B2L,
                       sm_alpha0, run_sm, get_logger, dump)

log = get_logger("verify_running")
u0 = 1.0 / sm_alpha0()
t_max = np.log(1e19 / MZ)

t1, u1 = run_sm(u0, t_max, two_loop=False)
t2, u2 = run_sm(u0, t_max, two_loop=True)
a1, a2 = np.real(1.0 / u1), np.real(1.0 / u2)

scales = [1e3, 1e4, 1e6, 1e10, 1e13, 1e16, 1e19]
rows = []
max_dev = 0.0
for mu in scales:
    t = np.log(mu / MZ)
    j = int(np.argmin(np.abs(t1 - t)))
    dev = (a2[:, j] - a1[:, j]) / a1[:, j] * 100.0
    max_dev = max(max_dev, float(np.max(np.abs(dev))))
    rows.append((mu, a2[:, j].copy(), dev.copy()))
    log.info("mu=%9.2e GeV  alpha1=%.6f alpha2=%.6f alpha3=%.6f  "
             "(2L-1L)/1L = (%+.3f, %+.3f, %+.3f) %%",
             mu, a2[0, j], a2[1, j], a2[2, j], dev[0], dev[1], dev[2])

# dense-grid maximum (independent of the printed sample points)
dev_dense = (a2 - a1) / a1 * 100.0
max_dev_dense = float(np.max(np.abs(dev_dense)))
log.info("C1: dense-grid max |2L-1L| = %.3f %%", max_dev_dense)
assert max_dev_dense <= 1.2, "C1 dense failed"

# --- C1/C2 ---------------------------------------------------------------
j1 = int(np.argmin(np.abs(t1 - np.log(1e3 / MZ))))
dev_1tev = (a2[:, j1] - a1[:, j1]) / a1[:, j1] * 100.0
log.info("C2 check: alpha_3 shift at 1 TeV = %+.3f %% (expected about -0.68)", dev_1tev[2])
assert abs(dev_1tev[2] + 0.68) < 0.10, "C2 failed"
assert max_dev <= 1.2, "C1 failed: max |shift| exceeds 1.2%"
log.info("C1 PASS: max |2L-1L| over [1 TeV, 1e19 GeV] = %.3f %% <= 1.2 %%", max_dev)

# --- C3: n_f mismatch (one loop) ----------------------------------------
b5 = 23.0 / 3.0
b6 = 7.0
t_mt = np.log(MT_POLE / MZ)
u_s = 1.0 / ALPHA_S_MZ
u5_mt = u_s + (b5 / (2 * np.pi)) * t_mt
u6_back = u5_mt - (b6 / (2 * np.pi)) * t_mt
alpha_s_6flav_at_mz = 1.0 / u6_back
rel_nf = (alpha_s_6flav_at_mz - ALPHA_S_MZ) / ALPHA_S_MZ * 100.0  # negative: 6 flavors -> smaller alpha_s
log.info("C3: u5(m_t)=%.4f, running back with n_f=6 gives alpha_s(M_Z)=%.5f "
         "(shift %+.3f %%)", u5_mt, alpha_s_6flav_at_mz, rel_nf)
assert 0.6 < abs(rel_nf) < 1.0, "C3 failed"
log.info("C3 PASS: |shift| = %.3f %% in [0.6, 1.0]", abs(rel_nf))

# --- C4: U(1)_Y Landau pole (1 loop) ------------------------------------
u1_0 = 1.0 / sm_alpha0()[0]
t_landau = 2 * np.pi * u1_0 / B1L[0]
mu_landau = MZ * np.exp(t_landau)
log.info("C4: u1(M_Z)=%.4f, t_L=2*pi*u/b1=%.3f e-folds, mu_L=%.3e GeV",
         u1_0, t_landau, mu_landau)
assert 89.5 < t_landau < 91.0, "C4 failed"
log.info("C4 PASS")

# --- C5: input error propagation ----------------------------------------
du = ALPHA_S_MZ_ERR / ALPHA_S_MZ ** 2
rel_err = [ALPHA_S_MZ_ERR / ALPHA_S_MZ * 100.0]
for mu in [1e3, 1e16]:
    t = np.log(mu / MZ)
    u = u_s + (b5 / (2 * np.pi)) * t
    rel_err.append(du / u * 100.0)
    log.info("C5: at mu=%.0e GeV, u=%.3f, delta alpha/alpha = %.3f %%", mu, u, du / u * 100)
assert rel_err[1] < rel_err[0] and rel_err[2] < rel_err[1], "C5 failed"
log.info("C5 PASS: relative input error decreases with scale (0.76% -> 0.58% -> 0.13%)")

# --- write table ---------------------------------------------------------
lines = ["| $\\mu$ (GeV) | $\\alpha_1$ | $\\alpha_2$ | $\\alpha_3$ | "
         "$\\Delta\\alpha_1$ | $\\Delta\\alpha_2$ | $\\Delta\\alpha_3$ |",
         "|---|---|---|---|---|---|---|"]
for mu, a, dev in rows:
    lines.append("| $%.0e$ | %.5f | %.5f | %.5f | %+.3f%% | %+.3f%% | %+.3f%% |"
                 % (mu, a[0], a[1], a[2], dev[0], dev[1], dev[2]))
with open(__import__("os").path.join(__import__("sm_common").OUT, "sm_running_table.md"),
          "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

dump("running_results.json", {
    "max_dev_pct": max_dev,
    "max_dev_dense_pct": max_dev_dense,
    "dev_1tev_pct": dev_1tev.tolist(),
    "nf_mismatch_pct": rel_nf,
    "landau_efold": t_landau,
    "landau_mu_GeV": mu_landau,
    "input_rel_err_pct": rel_err,
})
log.info("DONE verify_running")
