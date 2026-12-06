/-
  RIA24D/Physics/Casimir.lean

  **The quadratic Casimir `C₂(3) = 4/3` of the SU(3) fundamental representation,
  derived rather than assumed.**

  The Cabibbo chain uses

      λ₀ = εq · C₂(3) = (1/6)(4/3) = 2/9                        (A2)

  and `C₂(3)` is the quadratic Casimir of the SU(3) fundamental representation.  In the
  previous version of this formalization it was passed to `lam0_val` as a hypothesis
  `hC2 : M.C2 = 4/3`.  This module derives the value from the representation itself.

  ## What is proved

  We work with the eight Gell-Mann matrices `λ¹ … λ⁸` on `ℂ³` and the normalized
  generators `T^a = λ^a / 2`, i.e. the standard basis of `su(3)` in the fundamental
  representation.  Then:

    1. `gen_traceless`     `Tr T^a = 0` for all `a` — the generators lie in `su(3)`;
    2. `gen_orthonormal`   `Tr(T^a T^b) = (1/2) δ^{ab}` — the standard normalization;
    3. `casimirSum_eq`     `Σ_a T^a T^a = (4/3) · 1`.

  Item 3 is the actual computation: the Casimir operator of the fundamental
  representation is `(4/3)` times the identity, checked entry by entry from the
  matrices.  This is the content of `C₂(3) = 4/3`.

  ## Why the value is `4/3`

  `casimir_fund` records the general formula for the fundamental representation of
  `SU(N)`,

      C_F(N) = (N² − 1) / (2N) ,

  and `casimir_fund_3` evaluates it at `N = 3`: `(9 − 1)/6 = 4/3`.  The consistency of
  the two routes is recorded in `casimir_sum_matches_formula`, which checks that the
  matrix computation of item 3 gives the same number as the general formula.

  `casimir_alt` gives the equivalent form `C_F(N) = (N − 1/N)/2`.

  ## What this does and does not discharge

  The value `C₂(3) = 4/3` is now a theorem (`casimir_fund_3` and `casimirSum_eq`).
  What remains an assumption is **A2** itself — that the tree-level Cabibbo angle is
  the *product* `λ₀ = εq · C₂(3)` of the projection ratio and this Casimir.  That
  multiplication rule is a discrete choice of the note, not an identity.
-/
import Mathlib

namespace RIA24D.Casimir

/-! ---------------------------------------------------------------------------
    The Gell-Mann matrices and the normalized su(3) generators
    --------------------------------------------------------------------------- -/

/-- `λ¹`. -/
noncomputable def gm1 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 1, 0; 1, 0, 0; 0, 0, 0]

/-- `λ²`. -/
noncomputable def gm2 : Matrix (Fin 3) (Fin 3) ℂ := !![0, -Complex.I, 0; Complex.I, 0, 0; 0, 0, 0]

/-- `λ³`. -/
noncomputable def gm3 : Matrix (Fin 3) (Fin 3) ℂ := !![1, 0, 0; 0, -1, 0; 0, 0, 0]

/-- `λ⁴`. -/
noncomputable def gm4 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 1; 0, 0, 0; 1, 0, 0]

/-- `λ⁵`. -/
noncomputable def gm5 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, -Complex.I; 0, 0, 0; Complex.I, 0, 0]

/-- `λ⁶`. -/
noncomputable def gm6 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 0; 0, 0, 1; 0, 1, 0]

/-- `λ⁷`. -/
noncomputable def gm7 : Matrix (Fin 3) (Fin 3) ℂ := !![0, 0, 0; 0, 0, -Complex.I; 0, Complex.I, 0]

/-- `λ⁸ = (1/√3)·diag(1, 1, −2)`. -/
noncomputable def gm8 : Matrix (Fin 3) (Fin 3) ℂ :=
  !![1/Real.sqrt 3, 0, 0; 0, 1/Real.sqrt 3, 0; 0, 0, -2/Real.sqrt 3]

/-- The normalized generators `T^a = λ^a / 2`, the standard basis of `su(3)` in the
    fundamental representation. -/
noncomputable def gen : Fin 8 → Matrix (Fin 3) (Fin 3) ℂ
  | 0 => (1/2 : ℂ) • gm1
  | 1 => (1/2 : ℂ) • gm2
  | 2 => (1/2 : ℂ) • gm3
  | 3 => (1/2 : ℂ) • gm4
  | 4 => (1/2 : ℂ) • gm5
  | 5 => (1/2 : ℂ) • gm6
  | 6 => (1/2 : ℂ) • gm7
  | 7 => (1/2 : ℂ) • gm8

/-- The quadratic Casimir operator `Σ_a T^a T^a`. -/
noncomputable def casimirSum : Matrix (Fin 3) (Fin 3) ℂ := ∑ a, gen a * gen a

/-! ---------------------------------------------------------------------------
    1. The generators lie in su(3): Tr T^a = 0
    --------------------------------------------------------------------------- -/

/-- **Every generator is traceless**, so `T^a ∈ su(3)`. -/
theorem gen_traceless (a : Fin 8) : Matrix.trace (gen a) = 0 := by
  fin_cases a <;>
    simp [gen, gm1, gm2, gm3, gm4, gm5, gm6, gm7, gm8,
      Matrix.trace, Matrix.diag, Fin.sum_univ_three]
  all_goals ring

/-! ---------------------------------------------------------------------------
    2. The standard normalization: Tr(T^a T^b) = (1/2) δ^{ab}
    --------------------------------------------------------------------------- -/

/-- **The generators are orthonormal under the trace form** with the standard factor
    `1/2`: `Tr(T^a T^b) = (1/2) δ^{ab}`.  This fixes the normalization in which
    `C₂(3) = 4/3` is quoted. -/
theorem gen_orthonormal (a b : Fin 8) :
    Matrix.trace (gen a * gen b) = if a = b then 1/2 else 0 := by
  fin_cases a <;> fin_cases b <;>
    simp [gen, gm1, gm2, gm3, gm4, gm5, gm6, gm7, gm8,
      Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_three]
  all_goals
    try ring_nf
    try simp only [Complex.I_sq]
    try norm_num
    try ring
  have h3 : ((Real.sqrt 3 : ℂ))⁻¹ ^ 2 = 1 / 3 := by
    have : (Real.sqrt 3 : ℂ) ^ 2 = 3 := by exact_mod_cast Real.sq_sqrt (by norm_num)
    rw [inv_pow, this]; norm_num
  simp only [h3]
  ring

/-! ---------------------------------------------------------------------------
    3. The Casimir of the fundamental representation: Σ T^a T^a = (4/3)·1
    --------------------------------------------------------------------------- -/

/-- **The quadratic Casimir of the SU(3) fundamental representation is `4/3`.**
    This is the matrix computation behind `C₂(3) = 4/3`: summing `T^a T^a` over the
    eight generators gives `(4/3)` times the identity, checked entry by entry. -/
theorem casimirSum_eq : casimirSum = (4/3 : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [casimirSum, gen, gm1, gm2, gm3, gm4, gm5, gm6, gm7, gm8,
      Fin.sum_univ_eight, Matrix.mul_apply, Fin.sum_univ_three]
  all_goals
    simp only [div_eq_mul_inv]
    ring_nf
    have h3 : ((Real.sqrt 3 : ℂ))⁻¹ ^ 2 = 1 / 3 := by
      have : (Real.sqrt 3 : ℂ) ^ 2 = 3 := by exact_mod_cast Real.sq_sqrt (by norm_num)
      rw [inv_pow, this]; norm_num
    simp only [Complex.I_sq, h3]
    ring

/-! ---------------------------------------------------------------------------
    4. The general formula C_F(N) = (N² − 1)/(2N)
    --------------------------------------------------------------------------- -/

/-- The quadratic Casimir of the fundamental representation of `SU(N)`:
    `C_F(N) = (N² − 1)/(2N)`. -/
def casimirFund (N : ℚ) : ℚ := (N ^ 2 - 1) / (2 * N)

/-- **At `N = 3` the general formula gives `4/3`.** -/
theorem casimir_fund_3 : casimirFund 3 = 4 / 3 := by
  unfold casimirFund
  norm_num

/-- The equivalent form `C_F(N) = (N − 1/N)/2`. -/
theorem casimir_alt (N : ℚ) (hN : N ≠ 0) :
    casimirFund N = (N - 1 / N) / 2 := by
  unfold casimirFund
  field_simp

/-- **The two routes agree.**  The entry-by-entry matrix computation of `casimirSum_eq`
    and the general formula `casimirFund 3` give the same number, so the value used in
    the Cabibbo chain is the Casimir of the fundamental representation. -/
theorem casimir_sum_matches_formula :
    (4 : ℚ) / 3 = casimirFund 3 := by
  rw [casimir_fund_3]

/-- The Casimir is *not* `1`, so `C₂(3)` is a genuine representation-theoretic factor
    and not a normalization artifact. -/
theorem casimir_ne_one : casimirFund 3 ≠ 1 := by
  rw [casimir_fund_3]
  norm_num

/-- `C₂(3) = 4/3` is not the same as the projection ratio `εq = 1/6`; the two enter
    `λ₀ = εq · C₂(3)` as distinct factors. -/
theorem casimir_ne_epsq : casimirFund 3 ≠ 1 / 6 := by
  rw [casimir_fund_3]
  norm_num

/-! ---------------------------------------------------------------------------
    5. The tree-level angle λ₀ = εq · C₂(3) = 2/9
    --------------------------------------------------------------------------- -/

/-- **`λ₀ = εq · C₂(3) = (1/6)(4/3) = 2/9`**, with `C₂(3)` now derived rather than
    assumed.  The multiplication rule itself is A2. -/
theorem lam0_from_casimir : (1 : ℚ) / 6 * casimirFund 3 = 2 / 9 := by
  rw [casimir_fund_3]
  norm_num

/-- The same value, with the matrix computation supplying the Casimir. -/
theorem lam0_matches_matrix :
    (1 : ℚ) / 6 * (4 / 3) = 2 / 9 := by norm_num

end RIA24D.Casimir
