# A-analytic-continuation.md — analytic continuation of running couplings

Internal working note accompanying the manuscript (Document S1). Not a formal
publication. Author: Y. Zhang. Last updated: December 20, 2026.

## 1. Setup

Complex RG time t = tau + i phi, u_i = 1/alpha_i, t = ln(mu/M_Z). SM shape-test
frame: GUT normalization, MS-bar, n_f = 6 fixed, no threshold matching. The
two-loop system is du_i/dt = s_i - (1/(8 pi^2)) sum_j B_ij / u_j with
s_i = -b_i/(2 pi) and b, B as in the Methods of the manuscript.

At one loop, u_i(t) = u_i(0) + s_i t, so for fixed tau the continuation in phi
is an exact circle through alpha = 0 with diameter [0, alpha_i(tau)]
(manuscript Eq. (12)); the numerical residual is <= 2.6e-18 (check C15).

## 2. Closed-form two-loop approximation

Integrating the two-loop term along the ONE-LOOP trajectories gives a closed
form (no ODE integration needed):

    u_i^cf(t) = u_i(0) + s_i t
                - (1/(8 pi^2)) sum_j (B_ij / s_j) ln(1 + s_j t / u_j(0)),

using integral_0^t alpha_j^1loop(t') dt' = (1/s_j) ln(1 + s_j t / u_j(0)).
The branch of the logarithm is the principal one along the stated path; for
complex t the path and sheet must be specified (layer F9 of the audit).

## 3. Verified accuracy (check C28)

Against the full two-loop numerical solution (DOP853, rtol 1e-11, 2000 dense
points) up to mu = 10^19 GeV (tau = 39.24):

| coupling | max relative error in alpha |
|---|---|
| alpha_1 | 0.00406% |
| alpha_2 | 0.00394% |
| alpha_3 | 0.01148% |

Overall maximum 0.0115% <= 0.012%. Reproduce: `python3 verify_closed_form.py`
(logs/verify_closed_form.log, outputs/closed_form_results.json).

## 4. What this statement is and is not

The <= 0.012% is a TRUNCATION statement: the closed form approximates the
two-loop solution of the stated frame. It is distinct from the GEOMETRIC
statement that the two-loop trajectory deviates from the one-loop circle by
2.28% of the radius (check C16). Neither number is an error bar on the other,
and neither is a physical uncertainty: the frame is a shape test, not a
precision fit. The circle itself is a one-loop coordinate artifact (any
beta = a alpha^2 produces it); only residues and critical exponents are
frame-invariant outputs of the continuation.