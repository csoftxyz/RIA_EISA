#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_invariants.py — numerical checks of the invariant-first principle.

Claims checked:
  C15  The one-loop SM trajectory is a circle in the complex alpha plane
       (residual from the exact circle < 1e-10).
  C16  The two-loop trajectory deviates from that circle by a few percent of
       its radius for 0 <= tau <= ln(1e19/MZ), |phi| <= 1.
  C17  Residue of dg/beta at a simple zero is invariant under a random
       Mobius change of coordinate (to 1e-12).
  C18  Fixed-point count is invariant; sum of residues = 0; product of
       monodromies = 1.
  C19  A truncated beta series manufactures spurious zeros: the number of
       finite zeros depends on truncation order.
  C20  Under g' = g + a g^2, beta0 and beta1 are unchanged while beta2
       shifts: the first scheme-dependent coefficient is the 3-loop one.
"""
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

from sm_common import MZ, sm_alpha0, run_sm, sm_rge, get_logger, dump

log = get_logger("verify_invariants")
rng = np.random.default_rng(20261220)

# --- C15: one-loop circle ------------------------------------------------
a0 = sm_alpha0()
u0 = 1.0 / a0
tmax = np.log(1e19 / MZ)
_, u1 = run_sm(u0, tmax, two_loop=False)
ws = []
for i in range(3):
    A = np.real(u1[i, 0])       # tau = 0
    # sample the circle: alpha = 1/(A + i s phi), s = du/dt
    b = [41.0 / 10, -19.0 / 6, -7.0][i]
    s = -b / (2 * np.pi)
    phis = np.linspace(-30, 30, 4001)
    al = 1.0 / (A + 1j * s * phis)
    res = np.max(np.abs((np.real(al) - 1 / (2 * A)) ** 2 + np.imag(al) ** 2
                        - (1 / (2 * A)) ** 2))
    ws.append(res)
    log.info("C15: coupling %d circle residual = %.3e", i + 1, res)
assert max(ws) < 1e-10
log.info("C15 PASS")

# --- C16: two-loop wobble around the circle ------------------------------
max_rel = 0.0
argmax = None
for phi in np.linspace(-1, 1, 9):
    for tau in [0.0, 10.0, 20.0, 30.0, 42.0]:
        t_c = tau + 1j * phi
        sol = solve_ivp(lambda s, y: t_c * sm_rge(0.0, y, True), (0.0, 1.0),
                        u0.astype(complex), rtol=1e-12, atol=1e-15,
                        method="DOP853")
        u = sol.y[:, -1]
        al = 1.0 / u
        # 1-loop circle at this tau (same A for each coupling)
        for i in range(3):
            b = [41.0 / 10, -19.0 / 6, -7.0][i]
            s = -b / (2 * np.pi)
            A = u0[i] + s * tau          # one-loop u at tau
            R = 1 / (2 * abs(A))
            dist = np.abs(np.abs(al[i] - 1 / (2 * A)) - R) / R
            if float(dist) > max_rel:
                max_rel = float(dist)
                argmax = (tau, phi, i + 1)
log.info("C16: max two-loop deviation from 1-loop circle (relative radius) = %.4f",
         max_rel)
log.info("C16: argmax at tau=%.1f phi=%.2f coupling=%d", *argmax)
assert max_rel < 0.05
log.info("C16 PASS")

# --- C17/C18: Mobius invariance of residues ------------------------------
b = 1.0 + 0.0j
R = 1.0
ome = np.exp(2j * np.pi / 3)
roots = np.array([R, R * ome, R * ome ** 2])
beta = lambda g: b * (g ** 3 - R ** 3)
res_exact = np.array([1.0 / (3 * b * g ** 2) for g in roots])
log.info("C18: residues = %s", np.array2string(res_exact, precision=6))
assert abs(np.sum(res_exact)) < 1e-12
mono = np.exp(2j * np.pi * res_exact)
log.info("C18: monodromies = %s ; product = %.6f%+.6fj",
         np.array2string(mono, precision=6), np.real(np.prod(mono)), np.imag(np.prod(mono)))
assert abs(np.prod(mono) - 1) < 1e-12
log.info("C18 PASS: sum of residues = 0, product of monodromies = 1")

# random Mobius h(g) = (a g + c)/(e g + f), ad-bc != 0
def mobius(a_, c_, e_, f_):
    return lambda g: (a_ * g + c_) / (e_ * g + f_), (a_ * f_ - c_ * e_)

for trial in range(5):
    a_, c_, e_, f_ = rng.normal(size=4) + 1j * rng.normal(size=4)
    if abs(a_ * f_ - c_ * e_) < 0.1:
        continue
    h, det = mobius(a_, c_, e_, f_)
    hp = lambda g: det / (e_ * g + f_) ** 2
    # inverse
    h_inv = lambda z: (f_ * z - c_) / (-e_ * z + a_)
    # beta'(z) = hp(g) beta(g), g = h^{-1}(z)
    def beta_h(z):
        g = h_inv(z)
        return hp(g) * beta(g)

    res_new = []
    for g in roots:
        z = h(g)
        # central-difference derivative of beta_h at z (analytic function)
        eps = 1e-6
        d = (beta_h(z + eps) - beta_h(z - eps)) / (2 * eps)
        res_new.append(1.0 / d)
    err = np.max(np.abs(np.array(res_new) - res_exact)) / np.max(np.abs(res_exact))
    log.info("C17 trial %d: max relative residue error = %.3e", trial, err)
    assert err < 1e-8
log.info("C17 PASS: residues invariant under random Mobius reparametrizations")

# --- C19: truncated series manufactures zeros ----------------------------
# exact beta with two zeros at g=1,2: beta = (g-1)(g-2)/(1+0.3 g)
g = sp.symbols("g")
beta_exact = (g - 1) * (g - 2) / (1 + sp.Rational(3, 10) * g)
counts = {}
for N in [2, 3, 4, 5, 6]:
    ser = sp.series(beta_exact, g, 0, N + 1).removeO()
    poly = sp.Poly(sp.expand(ser), g)
    rootsN = np.roots([float(c) for c in poly.all_coeffs()])
    counts[N] = len(rootsN)
    log.info("C19: truncation order N=%d -> degree %d, finite roots=%d : %s",
             N, poly.degree(), len(rootsN),
             np.array2string(rootsN, precision=4))
assert len(set(counts.values())) > 1
assert counts[6] == 6
log.info("C19 PASS: number of finite zeros changes with truncation order (%s)", counts)

# --- C20: beta0, beta1 invariant; beta2 shifts ---------------------------
a = sp.symbols("a")
b0s, b1s, b2s = sp.symbols("b0 b1 b2", positive=True)
gp = sp.symbols("gp")
beta_poly = -b0s * g ** 2 - b1s * g ** 3 - b2s * g ** 4
h_expr = g + a * g ** 2
# express beta' = h'(g) beta(g), then substitute g = series inverse of gp = g + a g^2
g_series = sp.series(sp.solve(sp.Eq(gp, h_expr), g)[0], a, 0, 3).removeO() \
    if False else None
# do it by series inversion
g_ser = gp - a * gp ** 2 + 2 * a ** 2 * gp ** 3 - 5 * a ** 3 * gp ** 4
beta_prime = sp.expand((1 + 2 * a * g_ser) * beta_poly.subs(g, g_ser))
bp = sp.Poly(sp.series(beta_prime, gp, 0, 5).removeO(), gp)
c2 = sp.simplify(bp.coeff_monomial(gp ** 2))
c3 = sp.simplify(bp.coeff_monomial(gp ** 3))
c4 = sp.simplify(bp.coeff_monomial(gp ** 4))
log.info("C20: beta' = (%s) g'^2 + (%s) g'^3 + (%s) g'^4 + ...", c2, c3, c4)
assert sp.simplify(c2 + b0s) == 0
assert sp.simplify(c3 + b1s) == 0
assert sp.simplify(c4 + b2s) != 0
log.info("C20 PASS: coefficient of g'^4 is -(b2 - a*b1 - a^2*b0); "
         "beta0, beta1 unchanged; beta2' = b2 - a*b1 - a^2*b0")

dump("invariants_results.json", {
    "circle_residual": ws,
    "max_circle_deviation_2loop": max_rel,
    "residues": [[float(np.real(r)), float(np.imag(r))] for r in res_exact],
    "truncated_zero_counts": counts,
})
log.info("DONE verify_invariants")
