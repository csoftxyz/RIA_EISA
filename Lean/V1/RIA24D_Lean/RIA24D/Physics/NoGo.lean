/-
  RIA24D/Physics/NoGo.lean

  Section 6 and Section 8 of the 24D companion note.

  Theorem 6.1 (no-go for δ_CKM): with Z₃ charges q_i and a breaking
  operator of grade q_j − q_i, the rephasing-invariant phase of
  V_us V_cb V_ub* telescopes to zero modulo 3, hence J_CKM ≡ 0.
  Equation (21) is exactly the integer identity
      (q₂−q₁) + (q₃−q₂) − (q₃−q₁) = 0.

  Theorem 8.1 (dimensional no-go): a dimensionless algebraic structure
  is invariant under rescaling of all dimensionful inputs, so it cannot
  single out a scale M₀.  We formalize this as the scaling principle:
  a scale-invariant predicate cannot have a unique nonzero witness.

  The electroweak value sin²θ_W(M_GUT) = 3/8 is dimensionless; the
  running down to M_Z and the withdrawn value 11/44 are recorded.
-/
import Mathlib

namespace RIA24D.NoGo

/-- Equation (21) over the integers: the three grade differences telescope. -/
theorem ckm_phase_telescoping (q₁ q₂ q₃ : ℤ) :
    (q₂ - q₁) + (q₃ - q₂) - (q₃ - q₁) = 0 := by
  ring

/-- The same identity in ZMod 3: the phase vanishes modulo 3. -/
theorem ckm_phase_mod3 (q₁ q₂ q₃ : ZMod 3) :
    (q₂ - q₁) + (q₃ - q₂) - (q₃ - q₁) = 0 := by
  ring

/-- Corollary of Theorem 6.1: no Z₃ charge assignment yields a nonzero
    CKM phase, so the Jarlskog invariant vanishes identically in this sector. -/
theorem jckm_phase_zero (q₁ q₂ q₃ : ZMod 3) :
    ((q₂ - q₁) + (q₃ - q₂) - (q₃ - q₁) : ZMod 3) = 0 :=
  ckm_phase_mod3 q₁ q₂ q₃

/-- Theorem 8.1, scaling form: a predicate invariant under all positive
    rescalings cannot have a unique nonzero witness. -/
theorem no_unique_scale (F : ℝ → Prop)
    (hinv : ∀ t M : ℝ, t > 0 → (F M ↔ F (t * M)))
    (M₀ : ℝ) (hM₀ : F M₀) (hM₀ne : M₀ ≠ 0) :
    ¬ ∀ M, F M → M = M₀ := by
  intro huniq
  have h2 : F (2 * M₀) := (hinv 2 M₀ (by norm_num)).mp hM₀
  have heq : 2 * M₀ = M₀ := huniq (2 * M₀) h2
  have : M₀ = 0 := by linarith
  exact hM₀ne this

/-- **The SU(5) normalization gives `sin²θ_W(M_GUT) = 3/8`.**

    At the unification scale the couplings unify, `g₁ = g₂ = g`, and the
    hypercharge coupling is `g₁ = √(5/3)·g'`, i.e. `g'² = (3/5)·g²`.  Then

        sin²θ_W = g'² / (g'² + g²) = (3/5)g² / ((3/5)g² + g²) = 3/8.

    The relation `g'² = (3/5)·g²` is the external GUT input (the factor 5/3 is
    the normalization of the hypercharge generator inside su(5)); the
    conclusion is a theorem.  This replaces the earlier vacuous statement
    `(3 : ℚ) / 8 = 3 / 8`. -/
theorem sin2_theta_w_gut (g g' : ℝ) (hg : g ≠ 0)
    (hnorm : g' ^ 2 = (3 / 5) * g ^ 2) :
    g' ^ 2 / (g' ^ 2 + g ^ 2) = 3 / 8 := by
  have h1 : 0 < g ^ 2 := sq_pos_of_ne_zero hg
  have hden : g' ^ 2 + g ^ 2 ≠ 0 := by
    rw [hnorm]
    have h2 : 0 < (3 / 5) * g ^ 2 := by positivity
    linarith
  rw [div_eq_div_iff hden (by norm_num), hnorm]
  ring

/-- The withdrawn v1 value 11/44 is just 1/4, not the GUT value. -/
theorem withdrawn_value : (11 : ℚ) / 44 = 1 / 4 := by norm_num

theorem gut_ne_withdrawn : (3 : ℚ) / 8 ≠ 11 / 44 := by norm_num

end RIA24D.NoGo
