# VERIFICATION.md — claim → code → log

Reproduce: `cd code && bash run_all.sh` (about 1 min). Every script contains `assert`s; any failure exits non-zero and `run_all.sh` (with `set -e`) stops. Logs in `logs/`, machine-readable values in `outputs/*.json`, figures (2D, 3D, the summary figure, the alignment impact figure, the decision tree, the residual-anatomy figure, the mismatch-index definition figure fig10_mismatch_definition, and the graphical abstract) in `figures/`. The analytic-continuation note `A-analytic-continuation.md` (Document S1) documents the closed-form two-loop approximation checked by C28. C29 is a formal input/truncation decomposition of the CDF II W-mass residual using a published W-mass parametrization, not a new electroweak global fit; it reports the documented quadrature (5.4 MeV), the unexplained remainder (>=72.7 MeV), the pull z=7.2 and the mismatch index M=0.86 (ledger E); using the published Gfitter total theory width 7.0 MeV (Haller et al., EPJC 78, 675 (2018), including correlations and indirect constraints) as an alternative denominator gives E_doc=11.7 MeV, z=6.7, M=0.85. The wrong-frame m_t insertion (−59.4 MeV) and the 1L-only conversion residual (~16 MeV) are supplemental Remark S1 pedagogical illustrations, not budget rows. C30 is an alignment ledger and mismatch index built entirely from published central values and quoted uncertainties (Abbate et al. PRD 83, 074021 Table 1; Pich & Rodríguez-Sánchez PRD 94, 034027; Pich arXiv:1412.6326; Beneke & Jamin JHEP 09 (2008) 044; PDG 2024 QCD review); M = max(0, 1 − 1/z) with z = Δ_app/E_doc the standard difference pull, and for correlated estimates E_doc² = σ_A² + σ_B² − 2 Cov(A,B), reducing to quadrature for independent determinations (C_AB=0); same-data method variants use E_doc=Δ_app instead. The main text states the definition in three explicit steps, with a layer-entry table (how F1–F9, parametric inputs, setup errors and same-data variants enter E_doc), a two-width comparison table for CDF II (direct budget vs published Gfitter 7.0 MeV correlated width), and the definition figure fig10_mismatch_definition (gap → documented + residual; nine-layer entries; bounded map M(z)). No refit is performed.

**What these checks are.** They are internal-consistency and regression checks with explicit tolerances: each one re-derives a stated number from stated inputs and formulas and compares against an independently computed reference or an analytic identity. Most of them verify that widely used textbook/PDG inputs and conventions are being used consistently (e.g. C9–C14); they are not experimental tests of the Standard Model.

**QCD normalization (corrected in this version).** `verify_loops.py`, the QCD part of `verify_error_budget.py`, and `run_qcd` in `make_figures.py` use the standard MS-bar convention

  dα/dt = −β₀ α²/(2π) − β₁ α³/(8π²) − β₂ α⁴/(32π³),  t = ln μ,

with β₀ = 11 − 2n_f/3, β₁ = 102 − 38n_f/3, β₂ = 2857/2 − 5033 n_f/18 + 325 n_f²/54 (n_f = 5: β₀ = 23/3, β₁ = 116/3, β₂ = 180.907). An earlier version of `verify_loops.py` paired g²-normalized coefficients with the wrong π factors (two-loop term ×2, three-loop term ×8); the corrected cascade is C6–C8 below. The SM two-loop matrix in `sm_common.py` was already in the standard convention (B33 = −26 reproduces β₁(n_f=6) = 26) and is unchanged.

All numbers below carry: scheme/order (in the paper), input uncertainty, and a separate truncation/order entry where relevant. "Input ±" is propagated by `verify_error_budget.py`; truncation/order is never folded into it.

| ID | Claim | Script | Log / output | Measured |
|---|---|---|---|---|
| C1 | SM 1L→2L max relative shift ≤ 1.2% (n_f=6, no thresholds) | `verify_running.py` | `logs/verify_running.log` | dense max **1.147%** |
| C2 | α₃ shift at 1 TeV ≈ −0.68% | same | same | **−0.667%** |
| C3 | n_f=6 run down to M_Z shifts α_s(M_Z) by ~0.8% | same | same | **−0.792%** (α_s=0.11707) |
| C4 | 1-loop U(1)_Y Landau pole at 90.4 e-folds | same | same | **90.432**, 1.714e41 GeV |
| C5 | Input-error propagation 0.76%→0.57%→0.13% | same | same | **0.763 / 0.567 / 0.135 %** |
| C6 | QCD(n_f=5) 1L→2L @1 TeV ≈ −1.0% (standard MS-bar) | `verify_loops.py` | `logs/verify_loops.log` | **−1.027%** (α: 0.087744→0.086844) |
| C7 | 2L→3L @1 TeV ≈ −0.04% | same | same | **−0.039%** (α₃ℓ=0.086810) |
| C8 | Per-order ratio ≈ (α/π) × O(1) | same | same | step ratio **0.038**; local 2L/1L **4.74%**, 3L/2L **4.39%**, α/π = **3.76%** |
| C9 | α(0)/α(M_Z) = 1.0712 (F2/F5/F7 combined: physical running + hadronic input) | `verify_frames.py` | `logs/verify_frames.log` | **1.07118 ± 0.00007** |
| C10 | sin²θ MS/on-shell = 1.0366 | same | same | **1.03663 ± 0.00109** |
| C11 | m_t pole/MS = 1.0620; 1-loop conversion 4.59% | same | same | **1.06197 ± 0.01190**; 1L **1.04587** |
| C12 | Λ⁽⁵⁾ 1-loop 87.8 MeV vs 4-loop 210 MeV ⇒ ×2.39 | same | same | **0.08783 GeV**, factor **2.391 ± 0.159** |
| C13 | Λ⁽⁵⁾/Λ⁽⁶⁾ = 2.06 (1-loop matching) | same | same | **2.059** |
| C14 | (α_s/π)² = 1.41×10⁻³ | same | same | **1.4108e−3 ± 2.15e−5** |
| C15 | 1-loop complex-scale circle residual < 10⁻¹⁰ | `verify_invariants.py` | `logs/verify_invariants.log` | **≤2.6e−18** |
| C16 | 2-loop deviation from circle ≤ 5% of radius (|φ|≤1) | same | same | **2.28%** (τ=10, φ=0, α₃) |
| C17 | Residues invariant under random Möbius (<10⁻⁸) | same | same | **≤1.7e−9** |
| C18 | ΣRes=0 and Πmonodromy=1 (identities, not predictions: residue theorem on CP¹; additive period of t=∫dg/β) | same | same | 0 / 1.000000 |
| C19 | Truncated β series manufactures zeros | same | same | N=2..6 → **2,3,4,5,6** roots |
| C20 | β₀, β₁ fixed under g′=g+ag² (fixed normalization, mass-independent scheme); β₂ shifts | same | same | symbolic, pass |
| C21 | Scale band can be smaller than 2-loop shift (toy) | `verify_scale_variation.py` | `logs/verify_scale_variation.log` | band **1.548%** vs shift **5.285%** |
| C21b | Band independent of unknown C₂; ratio crosses 1 | same | same | C₂=0.05→1.0 gives shift/band **0.34→6.92** |
| C21c | Crossover C₂* where band = shift | same | same | **0.148** |
| C22 | 2-loop matching suppresses μ-band | same | same | **0.148%** (vs 1.548% at 1L) |
| C22b | Toy 3-loop matching suppresses further | same | same | **0.0758%** |
| C23 | Loop-shift input sensitivity: SM < 0.01 pp; QCD ≈ 0.012 pp | `verify_error_budget.py` | `logs/verify_error_budget.log` | SM **±0.0093 pp**; QCD **±0.0124 pp** |
| C24 | Input and truncation budgets kept separate | same | same | pass (table) |
| C25 | Residue convergence with truncation order | `verify_residue_convergence.py` | `logs/verify_residue_convergence.log` | **4.7e−2 (N=4) → 3.8e−11 (N=18)** |
| C26 | Finite zeros = N; physical zeros = 3 inside |g|<2 | same | same | **N**; **3** |
| C27 | Real QCD decoupling: known 2-loop constant 7/72 shifts α₆(m_t) by −(7/72)(α/π)²; 1-loop continuity band independent of it | `verify_qcd_threshold.py` | `logs/verify_qcd_threshold.log` | shift **−1.161e−4 (−0.0116%)**; band **1.607%** (band/|shift| ≈ 138) |
| C27b | Constant shifts the central value linearly in κ; band (computed without it) untouched | same | same | shift(κ=0.5) = **−5.98e−4**, shift(κ=1) = **−1.20e−3**, exact linearity |
| C28 | Closed-form two-loop approximation (A-analytic-continuation.md) accurate to ≤0.012% up to 10^19 GeV | `verify_closed_form.py` | `logs/verify_closed_form.log` | overall max **0.0115%** (α₃; α₁ 0.0041%, α₂ 0.0039%) |
| C29 | CDF II W-mass formal decomposition (Awramik parametrization): inputs / truncation / pull / index; Remark S1 counterfactuals supplemental | `verify_mw_budget.py` | `logs/verify_mw_budget.log` | gap **78.1 MeV**; inputs **3.70 MeV**; EW trunc. **~4 MeV**; documented SM quadrature **5.45 MeV**; unexplained **>=72.7 MeV**; E_doc **10.87 MeV**; **z=7.19, M=0.861**; Remark S1: wrong-frame insertion **−59.4 MeV**, 1L conversion residual **~16 MeV** |
| C30 | Alignment ledger + pull z = Δ_app/E_doc + mismatch index M = max(0, 1 − 1/z) on published values (ledgers A–E) | `verify_alignment.py` | `logs/verify_alignment.log` | thrust same-data envelope **0.1135–0.1240 (9.3%)**, M=0; τ CIPT/FOPT **6.3% at m_τ / 1.3% at M_Z**, M=0; thrust–lattice Δ=0.0049, **z=3.60, M=0.72**, open residual **3.12%** (below one order); EW–world Δ=0.0023, **z=0.78, M=0**; CDF II ledger E **z=7.19, M=0.861** |

Count: 30 main IDs (C1–C30) plus 4 sub-IDs (C21b, C21c, C22b, C27b) = **34 entries**.

## Environment

- Python 3.12.11, numpy 1.26.4, scipy 1.17.1, matplotlib 3.11.0, sympy 1.14.0, mpmath 1.3.0
- `MZ=91.1876`, `α_em^{-1}(M_Z)=127.930 ± 0.008`, `sin²θ_MS=0.23122 ± 0.00004`,
  `sin²θ_OS=0.22305` (from `M_W=80.377 ± 0.012`), `α_s(M_Z)=0.1180 ± 0.0009`,
  `m_t^pole=172.57 ± 0.29`, `m_t(m_t)=162.5 ± 1.8` GeV, `Λ⁽⁵⁾=210 ± 14` MeV.
- All ODE integrations use `solve_ivp(..., method="DOP853", rtol≤1e-11)`.
- QCD decoupling convention (C27): x = ln(m̄²(μ)/μ²); at μ = m̄(m̄) = 162.5 GeV, x = 0 and the two-loop constant is 7/72 (Chetyrkin–Kniehl–Steinhauser, Nucl. Phys. B 510 (1998) 61).

## Boundary statements (repeated from the paper)

- No new physics and no new multi-loop calculation; all numbers are reproducible checks of existing formulas/inputs.
- The SM two-loop table is a **shape test**: fixed n_f=6, no threshold matching. It is *not* a precision fit. The QCD n_f=5 ladder is a separate illustration; the two are not to be mixed.
- C21/C22 are a toy threshold model used to exhibit the logical structure of scale variation; they do not claim a QCD matching coefficient. The band's independence of the unknown constant holds **by construction** (the one-loop procedure never uses it); C27/C27b exhibit the same structure in real QCD with the *known* constant 7/72. In real QCD the band (1.6%) happens to be much larger than the constant shift (0.012%); the point is independence, not a universal hierarchy.
- C9 combines a definition change (F2), physical running and threshold matching (F5), and a real hadronic input shift (F7, Δα_had); it is not a pure scheme artifact.
- C18 checks identities (residue theorem on CP¹; the multiplicative monodromy product is 1 because the additive period of t = ∫dg/β around all poles vanishes). They are consistency checks, not independent predictions.
- C20 holds for redefinitions g′ = g + O(g²) at fixed normalization in a mass-independent scheme; the residue itself is not invariant under rescalings t → ct.
- C12 compares one-loop and four-loop *definitions* of Λ; it measures order dependence, not which value is "correct".
- C25/C26: for a truncated β the invariant must be accompanied by a convergence check; the total zero count tracks the truncation order.