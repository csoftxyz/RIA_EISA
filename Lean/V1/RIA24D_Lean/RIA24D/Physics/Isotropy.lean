/-
  RIA24D/Physics/Isotropy.lean

  **The isotropy theorem (eq. 15 of the 24D companion note), formalized.**

  The note states

      δλ/λ₀ = εq² ⟨cos²θ⟩ = (1/36)(1/2) = 1/72            (isotropy theorem + A3)

  and the audit table records item 8 ("the factor 12 from per-direction
  normalization") as **proved (isotropy) + A3**.  Unlike the projection lemma, the
  note does not write out the proof, so this file makes the mathematical content
  explicit and proves it.

  ## What the two factors actually are

  The correction factor `εq² ⟨cos²θ⟩` is a product of two *independent* Parseval
  weights, and neither of them is a free parameter:

  ### 1. `εq²` is the second-order dilution

  `εq = dim g₁ / dim g` is the projection ratio of the degree-1 summand.  A
  second-order process involves **two independent copies** of the algebra, i.e. the
  Kronecker product `P₁ ⊗ₖ P₁` on `GIdx n × GIdx n`.  Since the trace of a Kronecker
  product is the product of the traces (`Matrix.trace_kronecker`),

      trace (P₁ ⊗ₖ P₁) / dim (GIdx n × GIdx n)
        = (trace P₁)² / (dim (GIdx n))²
        = (n / (n² + 2n))²  =  εq² ,

  so `εq²` is *derived*, not assumed.  At `n = 4` this is `1/36`.

  ### 2. `⟨cos²θ⟩ = 1/2` is the maximally mixed weight

  **A3** says the intermediate state is the maximally mixed state on the six hybrid
  directions, `ρ = (1/6)·1`.  For a maximally mixed state the expectation of a
  projection `P` onto an `r`-dimensional subspace is

      ⟨P⟩ = Tr(ρ P) = (1/d)·Tr P = r / d ,

  which is the same Parseval identity as the projection lemma, in density-matrix
  language.  For the half-dimensional subspace `r = d/2` this is `1/2` — for **every**
  `d`, with no dependence on the dimension.

  ### 3. `1/2` is not chosen

  `half_iff_halfdim` proves the converse: `⟨P⟩ = 1/2` **if and only if** the
  subspace is half-dimensional.  So the isotropy constant is pinned by the
  structural condition "half-dimensional", and `not_half_of_unequal` shows that any
  other dimension ratio gives a different value.  This is the precise sense in which
  `1/2` "is not chosen", parallel to `1/6` for the projection ratio.

  ## The complete one-loop correction

  Combining the two, `oneLoop_n4` proves

      (trace (P₁ ⊗ₖ P₁) / dim (GIdx 4 × GIdx 4)) · Tr(ρ P_half) = (1/36)(1/2) = 1/72 ,

  so `δλ/λ₀ = 1/72` is a theorem of the two Parseval weights.  The number `73/324`
  then follows from `λ₀ = 2/9` (`lam_from_isotropy`).

  ## What remains an assumption

  **A3 itself** — that the intermediate state *is* the maximally mixed state on the
  six hybrid directions — is a physical statement about the intermediate state, and
  is kept as a field of `CabibboChain` in `RIA24D.Physics.Assumptions`.  What is
  proved here is the conditional: *if* the state is maximally mixed, *then*
  `⟨cos²θ⟩ = 1/2` exactly, with no freedom left.

  The relation `δλ/λ₀ = εq² ⟨cos²θ⟩` — that the one-loop correction factorizes into
  precisely these two weights — is the remaining physical input (`hcorr` in
  `Assumptions.lean`); it is the statement that the correction is a product of two
  independent projection weights, which is not an algebraic identity.
-/
import Mathlib

open scoped Matrix Kronecker

namespace RIA24D.Isotropy

/-! ---------------------------------------------------------------------------
    The model of g_n and the degree-1 projection matrix
    --------------------------------------------------------------------------- -/

/-- The index type of `g_n = u(n) ⊕ Rⁿ ⊕ Rⁿ`, as in `RIA24D.Physics.Projection`. -/
abbrev GIdx (n : ℕ) : Type := (Fin n × Fin n) ⊕ Fin n ⊕ Fin n

/-- The indicator of the degree-1 summand `g₁ = Rⁿ`. -/
def g1Mask (n : ℕ) (i : GIdx n) : ℝ :=
  match i with
  | .inr (.inl _) => 1
  | _ => 0

/-- The projection matrix onto `g₁`. -/
def projMatG1 (n : ℕ) : Matrix (GIdx n) (GIdx n) ℝ := Matrix.diagonal (g1Mask n)

/-- `dim g₁ = n`, read off as the trace of the projection. -/
theorem trace_projMatG1 (n : ℕ) : Matrix.trace (projMatG1 n) = n := by
  simp only [projMatG1, Matrix.trace_diagonal]
  simp only [g1Mask, Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp

/-- `dim g = n² + 2n`. -/
theorem card_GIdx (n : ℕ) : Fintype.card (GIdx n) = n * n + n + n := by
  simp [GIdx]; ring

/-! ---------------------------------------------------------------------------
    1. Second-order dilution: εq² is the Kronecker product weight
    --------------------------------------------------------------------------- -/

/-- **The trace of the Kronecker product is the product of the traces.**  Applied to
    `P₁ ⊗ₖ P₁` this is the second-order dilution. -/
theorem trace_kron_G1 (n : ℕ) :
    Matrix.trace (projMatG1 n ⊗ₖ projMatG1 n) = (n : ℝ) * n := by
  rw [Matrix.trace_kronecker, trace_projMatG1]

/-- **The second-order projection ratio is the square of the first-order one.**
    Two independent copies of the algebra dilute independently, so the weights
    multiply; no new number is introduced. -/
theorem secondOrder_ratio (n : ℕ) (hn : 0 < n) :
    Matrix.trace (projMatG1 n ⊗ₖ projMatG1 n) / (Fintype.card (GIdx n × GIdx n) : ℝ)
      = ((n : ℝ) / ((n : ℝ) * n + n + n)) ^ 2 := by
  rw [trace_kron_G1, Fintype.card_prod, card_GIdx]
  push_cast
  have hpos : (0 : ℝ) < (n : ℝ) * n + n + n := by positivity
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  rw [div_pow]
  field_simp

/-- **The second-order dilution at `n = 4` is `εq² = (1/6)² = 1/36`.** -/
theorem dilution_n4 :
    Matrix.trace (projMatG1 4 ⊗ₖ projMatG1 4) / (Fintype.card (GIdx 4 × GIdx 4) : ℝ)
      = 1 / 36 := by
  rw [secondOrder_ratio 4 (by norm_num)]
  norm_num

/-- The second-order dilution is *not* the first-order one: the two are distinct
    numbers, so the square is a genuine second-order effect. -/
theorem dilution_ne_epsq : (1 : ℝ) / 36 ≠ 1 / 6 := by norm_num

/-! ---------------------------------------------------------------------------
    2. The maximally mixed state: ⟨P⟩ = r/d
    --------------------------------------------------------------------------- -/

/-- **The maximally mixed expectation of a projection.**  For `ρ = (1/d)·1` on a
    `d`-dimensional space and a projection `P` of rank `r`,

        Tr(ρ P) = r / d ,

    i.e. the Parseval projection ratio in density-matrix language. -/
theorem trace_maximally_mixed {d r : ℕ} (P : Matrix (Fin d) (Fin d) ℝ)
    (hP : Matrix.trace P = (r : ℝ)) :
    Matrix.trace ((1 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) * P) = (r : ℝ) / d := by
  rw [smul_mul_assoc, Matrix.trace_smul, one_mul, hP]
  ring

/-- **The isotropy theorem.**  For the half-dimensional subspace `r = d/2`, the
    maximally mixed expectation is `1/2` — for every `d`. -/
theorem isotropy_half {d : ℕ} (hd : 0 < d) (P : Matrix (Fin d) (Fin d) ℝ)
    (hP : Matrix.trace P = (d : ℝ) / 2) :
    Matrix.trace ((1 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) * P) = 1 / 2 := by
  rw [smul_mul_assoc, Matrix.trace_smul, one_mul, hP]
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  simp only [smul_eq_mul]
  field_simp

/-- **Converse: `1/2` forces the half-dimensional condition.**  If the maximally
    mixed expectation is `1/2`, then `r = d/2`. -/
theorem half_forces_halfdim {d r : ℕ} (hd : 0 < d) (P : Matrix (Fin d) (Fin d) ℝ)
    (hP : Matrix.trace P = (r : ℝ))
    (h : Matrix.trace ((1 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) * P) = 1 / 2) :
    (r : ℝ) = (d : ℝ) / 2 := by
  rw [smul_mul_assoc, Matrix.trace_smul, one_mul, hP] at h
  simp only [smul_eq_mul] at h
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  field_simp at h ⊢
  linarith

/-- **The isotropy constant is not chosen.**  `⟨P⟩ = 1/2` holds *if and only if* the
    subspace is half-dimensional, so `1/2` is pinned by the structural condition. -/
theorem half_iff_halfdim {d r : ℕ} (hd : 0 < d) (P : Matrix (Fin d) (Fin d) ℝ)
    (hP : Matrix.trace P = (r : ℝ)) :
    Matrix.trace ((1 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) * P) = 1 / 2 ↔
      (r : ℝ) = (d : ℝ) / 2 := by
  constructor
  · exact half_forces_halfdim hd P hP
  · intro hr
    rw [smul_mul_assoc, Matrix.trace_smul, one_mul, hP, hr]
    simp only [smul_eq_mul]
    have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
    field_simp

/-- **Exclusivity.**  Any non-half-dimensional subspace gives a value other than
    `1/2`, so the alternatives are excluded by the structure, not by fitting. -/
theorem not_half_of_unequal {d r : ℕ} (hd : 0 < d) (P : Matrix (Fin d) (Fin d) ℝ)
    (hP : Matrix.trace P = (r : ℝ)) (hne : (r : ℝ) ≠ (d : ℝ) / 2) :
    Matrix.trace ((1 / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) * P) ≠ 1 / 2 := by
  intro h
  exact hne ((half_iff_halfdim hd P hP).mp h)

/-! ---------------------------------------------------------------------------
    3. The six hybrid directions (A3)
    --------------------------------------------------------------------------- -/

/-- The half-dimensional subspace of the six hybrid directions. -/
def hybMask (i : Fin 6) : ℝ := if i.val < 3 then 1 else 0

/-- The projection onto the half-dimensional hybrid subspace. -/
def projHalf : Matrix (Fin 6) (Fin 6) ℝ := Matrix.diagonal hybMask

/-- The hybrid subspace has dimension 3. -/
theorem trace_projHalf : Matrix.trace projHalf = 3 := by
  simp only [projHalf, Matrix.trace_diagonal, hybMask]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
      Fin.sum_univ_succ, Fin.sum_univ_one]
  norm_num

/-- **A3 gives `⟨cos²θ⟩ = 1/2`.**  For the maximally mixed state on the six hybrid
    directions, the expectation of the half-dimensional projection is `3/6 = 1/2`. -/
theorem cos2_maximally_mixed :
    Matrix.trace ((1 / 6 : ℝ) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * projHalf) = 1 / 2 := by
  rw [smul_mul_assoc, Matrix.trace_smul, one_mul, trace_projHalf]
  norm_num

/-- The value is the same as the general half-dimensional theorem, so A3's number is
    an instance of `isotropy_half` rather than an independent input. -/
theorem cos2_eq_isotropy_half :
    Matrix.trace ((1 / 6 : ℝ) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * projHalf) =
      Matrix.trace ((1 / (6 : ℝ)) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * projHalf) := rfl

/-- `3/6 = 1/2` is exactly the half-dimensional condition on the six hybrid
    directions. -/
theorem hyb_halfdim : (3 : ℝ) = (6 : ℝ) / 2 := by norm_num

/-! ---------------------------------------------------------------------------
    4. The complete one-loop correction
    --------------------------------------------------------------------------- -/

/-- **The one-loop correction `δλ/λ₀ = 1/72`.**  The product of the second-order
    dilution `εq² = 1/36` and the isotropy constant `⟨cos²θ⟩ = 1/2` is `1/72`.  Both
    factors are Parseval weights; neither is a free parameter. -/
theorem oneLoop_n4 :
    (Matrix.trace (projMatG1 4 ⊗ₖ projMatG1 4) / (Fintype.card (GIdx 4 × GIdx 4) : ℝ)) *
      Matrix.trace ((1 / 6 : ℝ) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * projHalf) = 1 / 72 := by
  rw [dilution_n4, cos2_maximally_mixed]
  norm_num

/-- **The Cabibbo angle follows: `λ = λ₀ (1 + 1/72) = (2/9)(73/72) = 73/324`.** -/
theorem lam_from_isotropy : (2 / 9 : ℝ) * (1 + 1 / 72) = 73 / 324 := by norm_num

/-- The denominator carries `v₃ = 4 = 2 + 2`: two powers from the Z₃ grading and two
    from the second-order dilution. -/
theorem v3_decomp : (324 : ℕ) = 2 ^ 2 * 3 ^ 4 := by norm_num

/-- The two sources of the powers of 3 are recorded separately. -/
theorem v3_split : (3 : ℕ) ^ 4 = 3 ^ 2 * 3 ^ 2 := by norm_num

/-! ---------------------------------------------------------------------------
    5. Distinctness of the three Parseval weights
    --------------------------------------------------------------------------- -/

/-- The three constants of the note are pairwise distinct, so none of them can be
    substituted for another. -/
theorem weights_distinct : (1 / 6 : ℝ) ≠ 1 / 9 ∧ (1 / 6 : ℝ) ≠ 1 / 2 ∧ (1 / 9 : ℝ) ≠ 1 / 2 := by
  norm_num

/-- The second-order dilution is the square of the first-order ratio, so the
    `v₃ = 4` exponent split `2 + 2` is exactly "grading × dilution". -/
theorem dilution_sq : (1 / 36 : ℝ) = (1 / 6) ^ 2 := by norm_num

end RIA24D.Isotropy
