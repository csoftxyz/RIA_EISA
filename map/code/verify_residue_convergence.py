#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_residue_convergence.py — residues of a truncated beta series converge
only after the truncation is inside the analyticity disk; the number of
"physical" zeros stabilises, the number of finite zeros does not.

Model: beta(g) = (g^3 - 1)/(1 + c g), c = 0.2, zeros at 1, omega, omega^2.
The pole is at g = -5, so the Taylor series around g=0 has radius 5.

Claims checked:
  C25  For truncation order N >= 4, the three physical residues converge
       geometrically to their exact values; by N = 18 the relative error is
       below 1e-9.
  C26  The total number of finite zeros equals N (truncation artifact),
       while the number of zeros inside |g| < 2 is 3 for all N >= 4.
"""
import numpy as np
import sympy as sp
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sm_common import FIG, get_logger, dump

log = get_logger("verify_residue_convergence")
mp.mp.dps = 50

c = sp.Rational(1, 5)
g = sp.symbols("g")
beta_exact = (g ** 3 - 1) / (1 + c * g)
ome = np.exp(2j * np.pi / 3)
roots_exact = np.array([1.0 + 0j, ome, ome ** 2])
# exact residues: 1/beta'(g*) = (1 + c g*)/(3 g*^2)
res_exact = np.array([(1 + 0.2 * z) / (3 * z ** 2) for z in roots_exact])
log.info("exact residues = %s", np.array2string(res_exact, precision=8))


def trunc_poly(N):
    s = sp.series(beta_exact, g, 0, N + 1).removeO()
    p = sp.Poly(sp.expand(s), g)
    coeffs = [complex(x) for x in p.all_coeffs()]
    return coeffs, p.degree()


def residues(N):
    coeffs, deg = trunc_poly(N)
    # high-precision roots via mpmath
    roots = mp.polyroots([mp.mpc(x) for x in coeffs], maxsteps=500, extraprec=200)
    roots = np.array([complex(r) for r in roots])
    phys = []
    for z in roots_exact:
        j = int(np.argmin(np.abs(roots - z)))
        phys.append(roots[j])
    phys = np.array(phys)
    # derivative of the truncated polynomial
    dcoeffs = np.array([c0 * (deg - k) for k, c0 in enumerate(coeffs[:-1])])
    dvals = np.polyval(dcoeffs, phys)
    res = 1.0 / dvals
    return roots, phys, res


Ns = list(range(4, 19))
rows = []
for N in Ns:
    roots, phys, res = residues(N)
    err = np.max(np.abs(res / res_exact - 1))
    n_inside = int(np.sum(np.abs(roots) < 2.0))
    rows.append((N, err, len(roots), n_inside))
    log.info("N=%2d  degree=%2d  finite roots=%2d  roots in |g|<2: %d  max rel residue err=%.3e",
             N, N, len(roots), n_inside, err)

# C25
errs = [r[1] for r in rows]
assert errs[-1] < 1e-9, "C25 failed"
assert all(errs[i + 1] <= errs[i] * 1.5 for i in range(len(errs) - 1)), "non-monotone"
log.info("C25 PASS: max relative residue error at N=%d is %.2e", Ns[-1], errs[-1])

# C26
assert all(r[3] == 3 for r in rows), "C26 failed: physical zero count not stable"
assert all(r[2] == r[0] for r in rows), "C26 failed: finite root count != N"
log.info("C26 PASS: finite roots = N for all N; roots inside |g|<2 = 3")

# figure
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.semilogy(Ns, errs, "o-", color="#2c6fbb", lw=1.6, ms=4)
ax.set_xlabel(r"truncation order $N$")
ax.set_ylabel(r"max relative residue error")
ax.set_title(r"Residue convergence for $\beta=(g^3-1)/(1+0.2g)$")
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(f"{FIG}/fig5_residue_convergence.pdf")
fig.savefig(f"{FIG}/fig5_residue_convergence.png", dpi=180)
plt.close(fig)
log.info("fig5 written")

dump("residue_convergence.json", {
    "rows": [{"N": r[0], "err": r[1], "finite_roots": r[2], "inside": r[3]} for r in rows]
})
log.info("DONE verify_residue_convergence")
