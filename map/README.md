# When 1% Is Just a Different Map
## Separating Physics from Convention in Precision Particle Physics

Yuxuan Zhang · Weitong Hu · Wei Zhang · December 20, 2026

Reproducibility package accompanying the Newton submission (`paper_newton.tex` / `paper_newton.pdf`).

## Files

- `VERIFICATION.md` — 34 checks (30 main IDs C1–C30 + 4 sub-IDs) → script → log → measured value, with the QCD normalization convention stated explicitly
- `A-analytic-continuation.md` — internal note (Document S1): closed-form two-loop approximation, verified by C28
- `code/` — 11 verification scripts + 4 figure scripts (2D, 3D, summary hero, alignment/tree/anatomy/mismatch-definition) + `run_all.sh`
- `logs/` — full logs of every run (incl. `run_all.log`)
- `outputs/` — machine-readable results (JSON + table md)
- `figures/` — main figures (2D and 3D versions, PDF/PNG), alignment impact figure, decision tree, residual-anatomy figure, the three-step mismatch-index definition figure (fig10_mismatch_definition) + `graphical_abstract`

## Reproduce

```bash
cd code
bash run_all.sh
```

About 1 min (Python 3.12, numpy/scipy/matplotlib/sympy/mpmath). Every script contains `assert`s; any failure exits non-zero and stops `run_all.sh` (`set -e`).

## Headline numbers (internal-consistency checks with explicit tolerances; input ± propagated, truncation/order listed separately)

| Quantity | Value | ID |
|---|---|---|
| SM 1ℓ→2ℓ max shift (n_f=6, shape test) | 1.147% ± 0.009 pp (input) | C1 |
| α₃ shift at 1 TeV (SM shape test) | −0.667% | C2 |
| n_f=6 run down to M_Z | −0.792% ± 0.006 pp | C3 |
| U(1)_Y 1-loop Landau pole | 90.43 e-folds ≈ 1.7×10⁴¹ GeV | C4 |
| QCD(n_f=5) 1ℓ→2ℓ @1 TeV (standard MS-bar) | −1.027% ± 0.012 pp | C6 |
| QCD 2ℓ→3ℓ @1 TeV | −0.039% | C7 |
| QCD per-order ratio vs α/π | 0.038 vs 0.0376 (O(1), not amplified) | C8 |
| α(0)/α(M_Z) (F2/F5/F7 combined) | 1.07118 ± 0.00007 | C9 |
| sin²θ MS/on-shell | 1.03663 ± 0.00109 | C10 |
| m_t pole/MS | 1.06197 ± 0.01190 (1L: 1.04587) | C11 |
| Λ⁽⁵⁾ 1-loop vs 4-loop | ×2.391 ± 0.159 | C12 |
| Λ⁽⁵⁾/Λ⁽⁶⁾ | 2.059 (same order only) | C13 |
| two-loop matching scale | (α_s/π)² = 1.41×10⁻³ ± 2×10⁻⁵ | C14 |
| 1-loop circle residual | ≤2.6×10⁻¹⁸ | C15 |
| 2-loop deviation from circle | 2.28% of radius | C16 |
| Möbius invariance of residues | ≤1.7×10⁻⁹ | C17 |
| truncated β zero count (N=2..6) | 2,3,4,5,6 | C19 |
| scale band vs 2-loop shift (toy) | 1.548% vs 5.285% | C21 |
| crossover C₂* | 0.148 | C21c |
| residue convergence (N=4→18) | 4.7×10⁻² → 3.8×10⁻¹¹ | C25 |
| real QCD decoupling constant shift | −(7/72)(α/π)² = −0.0116% | C27 |
| real QCD 1-loop continuity band | 1.607% (independent of the constant) | C27/C27b |
| closed-form 2-loop approximation accuracy | ≤0.012% up to 10^19 GeV (max 0.0115%) | C28 |
| CDF II W formal decomposition (ledger E) | 78.1 MeV gap; 5.4 MeV documented SM; ≥72.7 MeV unexplained; z=7.2, M=0.86 direct budget; z=6.7, M=0.85 with published Gfitter 7.0 MeV correlated theory width (−59 MeV counterfactual → Remark S1) | C29 |
| Alignment ledger (published values, no refit) | same-data thrust envelope 9.3%; τ CIPT/FOPT 6.3% at m_τ; thrust–lattice z=3.6, M=0.72 (open residual 3.1%, below one order); EW–world z=0.78, M=0; difference variance E_doc²=σ_A²+σ_B²−2Cov (quadrature for independent pairs) | C30 |

## Scope

No new physics, no new multi-loop calculation. The SM two-loop table is a **shape test** (fixed n_f=6, no thresholds). C21/C22 are a toy threshold model; C27/C27b repeat the structure in real QCD with the known two-loop decoupling constant. The checks are internal-consistency/regression checks, not experimental tests. Details: paper Methods and the end of `VERIFICATION.md`.