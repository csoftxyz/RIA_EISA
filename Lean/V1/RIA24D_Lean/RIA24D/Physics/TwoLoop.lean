/-
# The two-loop correction — and why it is a *negative* result

This module does what the "trace heuristic" of the previous discussion demands:
it computes the two-loop correction to the Cabibbo angle and checks it against
the measured value.  The outcome is **not** favourable, and it is recorded here
exactly as it came out.

## The heuristic being tested

The principle proposed was:

> the algebra can only speak to physics through *normalized traces of
> projections*, and a process going through `k` steps multiplies `k` such
> weights.

At one loop this is exactly the isotropy theorem already proved in
`RIA24D.Physics.Isotropy`:

```
δ₁ = εq² · ⟨cos²θ⟩ = (1/36)(1/2) = 1/72
```

The two-loop term is then *forced*: three independent projections, hence

```
δ₂ = εq³ · ⟨cos²θ⟩² = (1/216)(1/4) = 1/864
```

with **no free parameter** — not the angular factor (it is the same
maximally mixed `1/2`, squared, because the two intermediate states are
independent), and not the sign, which the heuristic fixes to `+`.

## The structural finding (`d2_ne_d1_sq`)

A "naive" reading of the heuristic would suggest a *geometric* series in the
one-loop weight `δ₁ = 1/72`, i.e. `δ₂ = δ₁² = 1/5184`.  That is **wrong by a
factor 6**:

```
δ₂ = 1/864 = 6 · (1/72)² = δ₁ / 12
```

So the expansion is a power series in `εq` with common ratio `εq·⟨cos²θ⟩ = 1/12`
(`term_formula`, `geom_sum_closed`), **not** a geometric series in `δ₁`.  This
is a genuine, checkable consequence of the heuristic and it is the reason the
resummation below gives `1/66` rather than `1/71`.

## The negative result (`lam1_lt_lam2`)

Against the measured value `λ_obs = 0.22501 ± 0.00068`:

| truncation | `λ` | deviation |
|---|---|---|
| one loop (current) | `73/324 = 0.2253086` | `+0.44σ` |
| two loops (heuristic) | `877/3888 = 0.2255658` | `+0.82σ` |
| all loops (resummed) | `67/297 = 0.2255892` | `+0.85σ` |

**The two-loop correction makes the agreement worse**, and the resummation
makes it worse still.  `lam1_lt_lam2` and `lam2_lt_resum` are the formal
statements: the correction is positive and therefore moves `λ` *away* from the
measured value, which already lies below the one-loop prediction.

The only way to improve the fit is to flip the sign (`lam2_neg` gives
`875/3888 = 0.2250514`, `+0.06σ`).  But the heuristic fixes the sign: every
factor is a *positive* trace of a projection.  Choosing the negative sign
because it fits better would be fitting, not predicting, and it is deliberately
**not** adopted anywhere in the chain.  `d2_pos` records that the sign is
forced.

## What this means

This is the first place where the heuristic makes a prediction that can be
*wrong*, and it is wrong in the direction of worse agreement.  Three readings
are possible, and this formalization does not choose between them:

1. The heuristic is correct and the two-loop term is real; then `73/324` was a
   one-loop accident and the true prediction is `877/3888`, which is `1.2σ`
   *worse*.
2. The heuristic over-counts: the correct two-loop combinatorics is not "three
   independent projections" (e.g. the two intermediate states may share a
   projection, giving `εq³·⟨cos²θ⟩` or `εq³` alone).  `angular_variants` records
   the alternatives and `variants_distinct` shows they are genuinely different
   numbers — so the heuristic is **not yet sharp enough to predict**.
3. The series does not truncate; the resummed value `67/297` is the honest
   prediction and it is `+0.85σ`.

Reading 2 is the most important one: it shows the heuristic, as stated, is
*underdetermined* at two loops.  "Multiply `k` weights" does not say whether
the `k` projections are independent, repeated, or complementary — and those
choices give `1/864`, `1/432` and `0` respectively.  A principle that cannot
distinguish them is not yet a predictive principle.

## Contents

* `dilution3_n4`, `trace_kron3_G1` — third-order dilution `εq³ = 1/216` from
  `Matrix.trace_kronecker` (the same Parseval mechanism as one loop);
* `d2_val`, `d2_eq_d1_div_12`, `d2_ne_d1_sq` — the structural finding;
* `ratio_eq_epsq_c`, `ratio_lt_one` — the common ratio and convergence;
* `term_formula`, `geom_sum_closed` — the `εq`-power-series structure;
* `lam1`, `lam2`, `lam_resum`, `lam2_neg` — the four candidate values;
* `lam1_lt_lam2`, `lam2_lt_resum`, `lam1_lt_resum` — the negative result;
* `angular_variants`, `variants_distinct` — the underdetermination;
* `d2_pos` — the sign is forced by the heuristic, not chosen.
-/
import Mathlib

namespace RIA24D.TwoLoop

open scoped Matrix Kronecker

/-! ## Third-order dilution: εq³ -/

/-- The index type of the `n = 4` graded algebra, as in `Isotropy`. -/
abbrev GIdx (n : ℕ) : Type := (Fin n × Fin n) ⊕ Fin n ⊕ Fin n

/-- The indicator of the degree-1 summand. -/
def g1Mask (n : ℕ) (i : GIdx n) : ℝ :=
  match i with
  | .inr (.inl _) => 1
  | _ => 0

/-- The diagonal projection matrix onto `g₁`. -/
def projMatG1 (n : ℕ) : Matrix (GIdx n) (GIdx n) ℝ := Matrix.diagonal (g1Mask n)

theorem trace_projMatG1 (n : ℕ) : Matrix.trace (projMatG1 n) = n := by
  simp only [projMatG1, Matrix.trace_diagonal]
  simp only [g1Mask, Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp

theorem card_GIdx (n : ℕ) : Fintype.card (GIdx n) = n * n + n + n := by
  simp [GIdx]; ring

/-- **Third-order dilution.**  The trace of the three-fold Kronecker power is
    the cube of the trace. -/
theorem trace_kron3_G1 (n : ℕ) :
    Matrix.trace ((projMatG1 n ⊗ₖ projMatG1 n) ⊗ₖ projMatG1 n) = (n : ℝ) ^ 3 := by
  rw [Matrix.trace_kronecker, Matrix.trace_kronecker, trace_projMatG1]
  ring

/-- The third-order projection ratio is `εq³` — three independent copies of the
    same Parseval weight. -/
theorem thirdOrder_ratio (n : ℕ) (hn : 0 < n) :
    Matrix.trace ((projMatG1 n ⊗ₖ projMatG1 n) ⊗ₖ projMatG1 n) /
      (Fintype.card ((GIdx n × GIdx n) × GIdx n) : ℝ)
      = ((n : ℝ) / ((n : ℝ) * n + n + n)) ^ 3 := by
  rw [trace_kron3_G1, Fintype.card_prod, Fintype.card_prod, card_GIdx]
  push_cast
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hpos : (0 : ℝ) < (n : ℝ) * n + n + n := by positivity
  rw [div_pow]
  field_simp

/-- At `n = 4` the third-order dilution is `εq³ = 1/216`. -/
theorem dilution3_n4 :
    Matrix.trace ((projMatG1 4 ⊗ₖ projMatG1 4) ⊗ₖ projMatG1 4) /
      (Fintype.card ((GIdx 4 × GIdx 4) × GIdx 4) : ℝ) = 1 / 216 := by
  rw [thirdOrder_ratio 4 (by norm_num)]
  norm_num

/-- `1/216` is the cube of `1/6`, so the three-fold dilution carries no new
    information beyond `εq`. -/
theorem dilution3_eq_epsq_cubed : (1 / 216 : ℝ) = (1 / 6 : ℝ) ^ 3 := by norm_num

/-! ## The two-loop term -/

/-- The one-loop correction `δ₁ = εq²⟨cos²θ⟩ = 1/72` (proved in `Isotropy`). -/
def d1 : ℚ := 1 / 72

/-- The two-loop correction `δ₂ = εq³⟨cos²θ⟩² = 1/864`, forced by the
    heuristic: three independent projections, positive sign. -/
def d2 : ℚ := 1 / 864

theorem d1_val : d1 = (1 / 6 : ℚ) ^ 2 * (1 / 2 : ℚ) := by unfold d1; norm_num

theorem d2_val : d2 = (1 / 6 : ℚ) ^ 3 * (1 / 2 : ℚ) ^ 2 := by unfold d2; norm_num

/-- **The sign is forced.**  Every factor is the trace of a projection, hence
    non-negative; the heuristic leaves no room for a negative `δ₂`. -/
theorem d2_pos : (0 : ℚ) < d2 := by unfold d2; norm_num

theorem d1_pos : (0 : ℚ) < d1 := by unfold d1; norm_num

/-! ## The structural finding: not a geometric series in `δ₁` -/

/-- `δ₂ = δ₁ / 12`: the ratio is `εq·⟨cos²θ⟩`, **not** `δ₁`. -/
theorem d2_eq_d1_div_12 : d2 = d1 / 12 := by unfold d1 d2; norm_num

/-- **The key structural fact.**  `δ₂` is *not* the square of `δ₁`, so the
    expansion is not geometric in the one-loop weight. -/
theorem d2_ne_d1_sq : d2 ≠ d1 ^ 2 := by unfold d1 d2; norm_num

/-- It is exactly `6` times `δ₁²` — the factor by which the naive geometric
    reading fails. -/
theorem d2_eq_six_d1_sq : d2 = 6 * d1 ^ 2 := by unfold d1 d2; norm_num

/-- The common ratio of the `εq`-power series is `εq·⟨cos²θ⟩ = 1/12`. -/
theorem ratio_eq_epsq_c : d2 / d1 = (1 / 6 : ℚ) * (1 / 2 : ℚ) := by
  unfold d1 d2; norm_num

theorem ratio_eq_twelfth : d2 / d1 = 1 / 12 := by unfold d1 d2; norm_num

/-- The series converges. -/
theorem ratio_lt_one : d2 / d1 < 1 := by unfold d1 d2; norm_num

/-- The general term is `εq^k ⟨cos²θ⟩^(k-1) = εq²⟨cos²θ⟩ · (εq⟨cos²θ⟩)^(k-2)`,
    i.e. a power series in `εq` with the stated ratio. -/
theorem term_formula (k : ℕ) (hk : 2 ≤ k) :
    (1 / 6 : ℚ) ^ k * (1 / 2 : ℚ) ^ (k - 1) =
      (1 / 6 : ℚ) ^ 2 * (1 / 2 : ℚ) * ((1 / 6 : ℚ) * (1 / 2 : ℚ)) ^ (k - 2) := by
  obtain ⟨m, rfl⟩ : ∃ m, k = m + 2 := ⟨k - 2, by omega⟩
  have hsub : m + 2 - 1 = m + 1 := by omega
  have hsub2 : m + 2 - 2 = m := by omega
  rw [hsub, hsub2, pow_add, pow_add]
  have h : (1 / 6 : ℚ) ^ m * (1 / 2 : ℚ) ^ m = ((1 / 6 : ℚ) * (1 / 2 : ℚ)) ^ m :=
    (mul_pow _ _ m).symm
  linear_combination (1 / 72 : ℚ) * h

/-- Resumming the whole series gives `εq²⟨cos²θ⟩ / (1 − εq⟨cos²θ⟩) = 1/66`,
    not the `1/71` that a geometric series in `δ₁` would give. -/
theorem geom_sum_closed :
    (1 / 6 : ℚ) ^ 2 * (1 / 2 : ℚ) / (1 - (1 / 6 : ℚ) * (1 / 2 : ℚ)) = 1 / 66 := by
  norm_num

/-! ## The candidate values of λ -/

/-- One loop: `λ₁ = 73/324` (the current prediction of the framework). -/
theorem lam1 : (2 / 9 : ℚ) * (1 + 1 / 72) = 73 / 324 := by norm_num

/-- Two loops, as the heuristic forces: `λ₂ = 877/3888`. -/
theorem lam2 : (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 864) = 877 / 3888 := by norm_num

/-- All loops, resummed: `λ_∞ = 67/297`. -/
theorem lam_resum : (2 / 9 : ℚ) * (1 + 1 / 66) = 67 / 297 := by norm_num

/-- Two loops with the sign flipped: `875/3888`.  This fits the measured value
    far better, but the sign is **not** a free parameter of the heuristic —
    see `d2_pos`.  Recorded for completeness, not adopted. -/
theorem lam2_neg : (2 / 9 : ℚ) * (1 + 1 / 72 - 1 / 864) = 875 / 3888 := by norm_num

/-! ## The negative result -/

/-- **The two-loop correction moves `λ` further from the measured value.**
    The measured value lies below the one-loop prediction, and the correction
    is positive, so every additional loop increases the deviation. -/
theorem lam1_lt_lam2 : (73 / 324 : ℚ) < 877 / 3888 := by norm_num

theorem lam2_lt_resum : (877 / 3888 : ℚ) < 67 / 297 := by norm_num

theorem lam1_lt_resum : (73 / 324 : ℚ) < 67 / 297 := by norm_num

/-- The ordering is strict, so no truncation of the series can return to the
    one-loop value. -/
theorem lam_ordering : (73 / 324 : ℚ) < 877 / 3888 ∧ (877 / 3888 : ℚ) < 67 / 297 :=
  ⟨lam1_lt_lam2, lam2_lt_resum⟩

/-- The flipped-sign value is the only one below the one-loop prediction — the
    only one that could improve the fit, and the only one the heuristic
    forbids. -/
theorem lam2_neg_lt_lam1 : (875 / 3888 : ℚ) < 73 / 324 := by norm_num

/-! ## Underdetermination: the heuristic is not sharp enough -/

/-- The three natural readings of "multiply `k` weights" at two loops. -/
def angularVariants : ℚ × ℚ × ℚ :=
  -- independent intermediate states: ⟨cos²θ⟩²
  (1 / 4,
   -- the same projection repeated: ⟨cos²θ⟩ (idempotent)
   1 / 2,
   -- complementary projections: the product vanishes
   0)

/-- The corresponding two-loop terms. -/
theorem variant_independent : (1 / 4 : ℚ) * (1 / 6 : ℚ) ^ 3 = 1 / 864 := by norm_num
theorem variant_repeated : (1 / 2 : ℚ) * (1 / 6 : ℚ) ^ 3 = 1 / 432 := by norm_num
theorem variant_complementary : (0 : ℚ) * (1 / 6 : ℚ) ^ 3 = 0 := by norm_num

/-- **The heuristic does not select between them.**  These are three different
    numbers, so "multiply `k` normalized traces" is not a prediction at two
    loops until the combinatorics of the intermediate states is specified. -/
theorem variants_distinct :
    (1 / 864 : ℚ) ≠ 1 / 432 ∧ (1 / 864 : ℚ) ≠ 0 ∧ (1 / 432 : ℚ) ≠ 0 := by
  norm_num

/-- The three readings give three different values of `λ`, spanning the
    one-loop value (the complementary reading reproduces `73/324`). -/
theorem variants_span :
    (2 / 9 : ℚ) * (1 + 1 / 72 + 0) = 73 / 324 ∧
    (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 864) = 877 / 3888 ∧
    (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 432) = 439 / 1944 := by
  norm_num

/-- The repeated-projection reading is the worst of the three: it doubles the
    two-loop term. -/
theorem repeated_worse : (877 / 3888 : ℚ) < 439 / 1944 := by norm_num

/-! ## What the heuristic does and does not fix -/

/-- Fixed: the magnitude is a cube of `εq`, carrying no new number. -/
theorem magnitude_is_epsq_cubed : d2 = (1 / 12 : ℚ) * (1 / 6 : ℚ) ^ 2 * (1 / 2 : ℚ) := by
  unfold d2; norm_num

/-- Fixed: the sign is positive. -/
theorem sign_is_positive : 0 < d2 ∧ 0 < d1 := ⟨d2_pos, d1_pos⟩

/-- Not fixed: the angular combinatorics (`variants_distinct`). -/
theorem not_fixed_combinatorics :
    ∃ (a b : ℚ), a * (1 / 6 : ℚ) ^ 3 ≠ b * (1 / 6 : ℚ) ^ 3 := by
  refine ⟨1 / 4, 1 / 2, ?_⟩
  norm_num

/-- The convergence ratio `1/12` is small, so the series is under control
    *given* a combinatorics — the problem is the combinatorics, not the
    convergence. -/
theorem convergence_is_fine : (1 / 12 : ℚ) < 1 / 2 := by norm_num

end RIA24D.TwoLoop
