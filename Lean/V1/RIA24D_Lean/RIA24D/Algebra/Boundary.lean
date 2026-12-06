/-
  RIA24D/Algebra/Boundary.lean — boundary cases of Theorem 2.1 (graded Jacobi).

  Theorem 2.1 states, for n ≥ 2 and R a field,

      the (α,c)-bracket satisfies Jacobi  ⇔  c(1+nα) = 1−α.

  The necessity direction (Jacobi.lean) needs n ≥ 2 because the (1,1,2)
  sector witness uses two distinct indices; the sufficiency direction
  (Sufficiency.lean) needs the extra hypothesis 1+n·c ≠ 0 to build the
  trace-shift map.  This file settles both boundary questions honestly:

  (A) The degenerate locus 1+n·c = 0 is a RED HERRING.  Over a CharZero
      field, the Jacobi condition c(1+nα)=1−α itself forces 1+n·c ≠ 0.
      Proof: if 1+n·c = 0 and c(1+nα)=1−α, then c = 1 and hence n+1 = 0,
      impossible in characteristic zero.  So the hypothesis `hc` in
      `jacobi_condition_implies` is redundant and we give a version without it.

  (B) For n = 0 and n = 1 the Jacobiator vanishes IDENTICALLY for every (α,c):
      n=0 makes g the zero algebra (Fin 0 empty, GElem 0 R a singleton);
      n=1 makes g0 1-dimensional abelian and g1,g2 1-dimensional, so the
      (1,1,2) residual (γ−1)(sψ'−s'ψ) is identically 0 and γ=1 cannot be
      recovered.  We prove Jacobi unconditionally and exhibit explicit
      counterexamples (α,c)=(0,0) on ℚ where Jacobi holds but γ≠1.  Hence
      the hypothesis n ≥ 2 is ESSENTIAL for necessity.

  Net result: for n ≥ 2 the condition is necessary and sufficient; for n=0,1
  Jacobi is a free theorem and the condition is sufficient but not necessary.
-/
import Mathlib
import RIA24D.Algebra.Bracket
import RIA24D.Algebra.Jacobi
import RIA24D.Algebra.Sufficiency
import RIA24D.Algebra.Isomorphism
open scoped BigOperators
-- The n=1 expansion uses a deliberately generous simp set for robustness.
set_option linter.unusedSimpArgs false

namespace RIA24D

/-- The Jacobi residual [X,[Y,Z]]+[Y,[Z,X]]+[Z,[X,Y]]. -/
def jacobiator (n : ℕ) (R : Type*) [CommRing R] (α c : R)
    (X Y Z : GElem n R) : GElem n R :=
  bracket n R α c X (bracket n R α c Y Z)
    + bracket n R α c Y (bracket n R α c Z X)
    + bracket n R α c Z (bracket n R α c X Y)

/-! ---------------------------------------------------------------------------
    (A) The degenerate locus 1 + n·c = 0 is disjoint from the Jacobi condition
    --------------------------------------------------------------------------- -/

section Degenerate
variable (n : ℕ) (R : Type*) [Field R] [CharZero R]

/-- Jacobi condition ⟹ 1 + n·c ≠ 0.  The trace-shift nondegeneracy hypothesis
    is therefore never an extra assumption over a characteristic-zero field. -/
theorem one_add_nc_ne_zero_of_condition (α c : R)
    (hcond : c * (1 + (n : R) * α) = 1 - α) :
    1 + (n : R) * c ≠ 0 := by
  intro hzero
  -- hcond − α·hzero gives c − 1 = 0, i.e. c = 1.
  have hc1 : c = 1 := by
    linear_combination (norm := ring_nf) hcond - α * hzero
  -- Substituting c = 1 into hzero gives (n:R) + 1 = 0.
  have hn1 : (n : R) + 1 = 0 := by
    rw [hc1] at hzero
    linear_combination (norm := ring_nf) hzero
  -- Impossible in characteristic zero: (n:R) + 1 = ↑(n+1) ≠ 0.
  have hne : (n : R) + 1 ≠ 0 := Nat.cast_add_one_ne_zero n
  exact hne hn1

/-- Sufficiency without the redundant `hc` hypothesis (CharZero field). -/
theorem jacobi_condition_implies_charzero (α c : R)
    (hcond : c * (1 + (n : R) * α) = 1 - α)
    (X Y Z : GElem n R) : jacobiator n R α c X Y Z = 0 := by
  have hc : 1 + (n : R) * c ≠ 0 := one_add_nc_ne_zero_of_condition n R α c hcond
  change bracket n R α c X (bracket n R α c Y Z)
      + bracket n R α c Y (bracket n R α c Z X)
      + bracket n R α c Z (bracket n R α c X Y) = 0
  exact jacobi_condition_implies n R α c hc hcond X Y Z

end Degenerate

/-! ---------------------------------------------------------------------------
    (B) n = 0 and n = 1: Jacobi is unconditional, γ = 1 is not necessary
    --------------------------------------------------------------------------- -/

section SmallN
variable (R : Type*) [CommRing R]

/-- For n=0, Fin 0 is empty so GElem 0 R is a subsingleton (the zero algebra). -/
instance gelem0_subsingleton : Subsingleton (GElem 0 R) :=
  ⟨fun X Y => by
    apply GElem.ext
    · ext i j; exact (Fin.elim0 i)
    · ext i; exact (Fin.elim0 i)
    · ext i; exact (Fin.elim0 i)⟩

/-- n=0: the Jacobiator vanishes for every (α,c) (everything is zero). -/
theorem jacobi_n0 (α c : R) (X Y Z : GElem 0 R) :
    jacobiator 0 R α c X Y Z = 0 := by
  exact Subsingleton.elim _ _

/-- Key identity for n=1: with only one index, dotp p q = p 0 * q 0 and
    the (1,1,2) residual is identically zero, so γ=1 cannot be forced. -/
lemma sector_112_vanishes_n1 (α c : R) (p p' q : Fin 1 → R) (i : Fin 1) :
    (gamma 1 R α c - 1) *
      (dotp 1 R p q * p' i - dotp 1 R p' q * p i) = 0 := by
  fin_cases i
  simp [dotp]
  ring

/-- n=1: the Jacobiator vanishes identically for every (α,c).  We expand the
    whole bracket in the single coordinate and close by ring. -/
theorem jacobi_n1 (α c : R) (X Y Z : GElem 1 R) :
    jacobiator 1 R α c X Y Z = 0 := by
  apply GElem.ext
  · ext i j <;> fin_cases i <;> fin_cases j
    simp [jacobiator, bracket, bracket00, bracket12, act01, act02, dotp, rankOne,
      gamma, Matrix.mulVec, dotProduct, Matrix.trace, Matrix.diag, Matrix.mul_apply,
      Matrix.one_apply, Fin.sum_univ_one]
    ring
  · ext i <;> fin_cases i
    simp [jacobiator, bracket, bracket00, bracket12, act01, act02, dotp, rankOne,
      gamma, Matrix.mulVec, dotProduct, Matrix.trace, Matrix.diag, Matrix.mul_apply,
      Matrix.one_apply, Fin.sum_univ_one]
    ring
  · ext i <;> fin_cases i
    simp [jacobiator, bracket, bracket00, bracket12, act01, act02, dotp, rankOne,
      gamma, Matrix.mulVec, dotProduct, Matrix.trace, Matrix.diag, Matrix.mul_apply,
      Matrix.one_apply, Fin.sum_univ_one]
    ring

end SmallN

/-- n=1: Jacobi holds at (α,c)=(0,0) but c(1+1·α) = 0 ≠ 1 = 1−α.
    So the condition is sufficient but NOT necessary for n=1. -/
theorem gamma_not_necessary_n1 :
    (∀ X Y Z : GElem 1 ℚ, jacobiator 1 ℚ (0 : ℚ) (0 : ℚ) X Y Z = 0) ∧
      ¬ ((0 : ℚ) * (1 + (1 : ℚ) * 0) = 1 - (0 : ℚ)) := by
  constructor
  · intro X Y Z
    exact jacobi_n1 ℚ 0 0 X Y Z
  · norm_num

/-- Same counterexample for n=0. -/
theorem gamma_not_necessary_n0 :
    (∀ X Y Z : GElem 0 ℚ, jacobiator 0 ℚ (0 : ℚ) (0 : ℚ) X Y Z = 0) ∧
      ¬ ((0 : ℚ) * (1 + (0 : ℚ) * 0) = 1 - (0 : ℚ)) := by
  constructor
  · intro X Y Z
    exact jacobi_n0 ℚ 0 0 X Y Z
  · norm_num

end RIA24D
