/-
  RIA24D/Algebra/Jacobi.lean

  Theorem 2.1 (Graded Jacobi) and the algebraic criterion.

  The brackets satisfy [X,[Y,Z]]+[Y,[Z,X]]+[Z,[X,Y]] = 0 for all X Y Z
  iff  c(1+nα) = 1−α.  We formalize the two critical sector identities
  exactly as in the note: γ = 1 is equivalent to c(1+nα) = 1−α, and in
  the (1,1,2) sector the Jacobi residual is (γ−1)(s ψ' − s' ψ).
-/
import Mathlib
import RIA24D.Algebra.Bracket

namespace RIA24D

section
variable (n : ℕ) (R : Type*) [CommRing R]

/-- trace of the rank-one matrix p qᵀ equals the dot product p·q. -/
lemma trace_outer (p q : Fin n → R) :
    Matrix.trace (rankOne n R p q) = dotp n R p q := by
  simp [rankOne, Matrix.trace, Matrix.diag, dotp]

/-- Dot product is symmetric. -/
lemma dotp_comm (p q : Fin n → R) : dotp n R p q = dotp n R q p := by
  unfold dotp
  apply Finset.sum_congr rfl
  intro i hi
  ring

/-- The rank-one matrix p qᵀ acts on r by (q·r) p. -/
lemma outer_mulVec (p q r : Fin n → R) (i : Fin n) :
    Matrix.mulVec (rankOne n R p q) r i = dotp n R q r * p i := by
  unfold rankOne Matrix.mulVec dotProduct dotp
  simp only
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro k hk
  ring

/-- The identity matrix acts on a vector by that vector. -/
lemma one_mulVec' (q : Fin n → R) (i : Fin n) :
    Matrix.mulVec (1 : Matrix (Fin n) (Fin n) R) q i = q i := by
  simpa using congrFun (Matrix.one_mulVec q) i

/-- trace of s • 1 is n • s. -/
lemma trace_smul_one (s : R) :
    Matrix.trace (s • (1 : Matrix (Fin n) (Fin n) R)) = (n : R) * s := by
  simp [Matrix.trace, Matrix.diag, nsmul_eq_mul]

/-- bracket12 as sum of a rank-one matrix and a scalar multiple of 1. -/
lemma bracket12_eq_sum (c : R) (p q : Fin n → R) :
    bracket12 n R c p q =
      rankOne n R p q + (c * dotp n R p q) • (1 : Matrix (Fin n) (Fin n) R) := by
  ext i j
  simp [bracket12, rankOne]

/-- Zero matrix acts trivially under act01. -/
lemma act01_zero (α : R) (v : Fin n → R) : act01 n R α (0 : Matrix (Fin n) (Fin n) R) v = 0 := by
  ext i; simp [act01]

/-- bracket12 with a zero vector is the zero matrix. -/
lemma bracket12_zero_right (c : R) (p : Fin n → R) : bracket12 n R c p 0 = 0 := by
  ext i j; simp [bracket12, dotp]

lemma bracket12_zero_left (c : R) (q : Fin n → R) : bracket12 n R c 0 q = 0 := by
  ext i j; simp [bracket12, dotp]

/-- act01 is linear in the matrix argument. -/
lemma act01_neg (α : R) (A : Matrix (Fin n) (Fin n) R) (v : Fin n → R) :
    act01 n R α (-A) v = -act01 n R α A v := by
  ext i; unfold act01; rw [Matrix.neg_mulVec]; simp [Matrix.trace]; ring

/-- γ = 1  iff  c(1+nα) = 1−α. -/
lemma gamma_eq_one_iff (α c : R) :
    gamma n R α c = 1 ↔ c * (1 + (n : R) * α) = 1 - α := by
  unfold gamma
  constructor <;> intro h <;> linear_combination h

/-- act01 of [p,q] on r:  (r·q) p + γ (p·q) r.  Proved by expanding
    the matrix-vector product and the trace into finite sums. -/
lemma act01_bracket12 (α c : R) (p q r : Fin n → R) (i : Fin n) :
    act01 n R α (bracket12 n R c p q) r i
      = dotp n R r q * p i + gamma n R α c * dotp n R p q * r i := by
  rw [bracket12_eq_sum n R]
  unfold act01
  rw [Matrix.add_mulVec, Matrix.trace_add]
  rw [Matrix.smul_mulVec, Matrix.trace_smul]
  rw [trace_outer n R, Matrix.trace_one]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, nsmul_eq_mul, Fintype.card_fin]
  rw [outer_mulVec n R]
  rw [one_mulVec' n R]
  rw [dotp_comm n R q r]
  unfold gamma
  ring

/-- Equation (8): sector (1,1,2). -/
lemma sector_112 (α c : R) (p p' q : Fin n → R) (i : Fin n) :
    -(act01 n R α (bracket12 n R c p' q) p i) + act01 n R α (bracket12 n R c p q) p' i
      = (gamma n R α c - 1) *
          (dotp n R p q * p' i - dotp n R p' q * p i) := by
  rw [act01_bracket12 n R, act01_bracket12 n R]
  unfold gamma dotp
  ring

end
section

/-- If the sector-(1,1,2) residual vanishes for all p,p',q then γ=1.
    We work over a field and n ≥ 2, using delta-function witnesses. -/
theorem gamma_eq_one_of_sector112 (n : ℕ) (R : Type*) [Field R] (hn : 2 ≤ n)
    (α c : R)
    (h : ∀ p p' q : Fin n → R, ∀ i : Fin n,
      (gamma n R α c - 1) *
        (dotp n R p q * p' i - dotp n R p' q * p i) = 0) :
    gamma n R α c = 1 := by
  classical
  let i0 : Fin n := ⟨0, by omega⟩
  let i1 : Fin n := ⟨1, by omega⟩
  have h01 : i0 ≠ i1 := by simp [i0, i1]
  let p : Fin n → R := fun k => if k = i0 then 1 else 0
  let p' : Fin n → R := fun k => if k = i1 then 1 else 0
  let q : Fin n → R := p
  have hpq : dotp n R p q = 1 := by
    unfold dotp
    simp only [p, q]
    rw [Finset.sum_eq_single i0]
    · simp
    · intro b hb hbi
      simp [hbi]
    · intro hi
      simp at hi
  have hp_at_i1 : p i1 = 0 := by simp [p, h01.symm]
  have hp'q : dotp n R p' q = 0 := by
    simp [dotp, p', q, hp_at_i1]
  have hres := h p p' q i1
  rw [hpq, hp'q] at hres
  simp [p'] at hres
  exact sub_eq_zero.mp hres

/-- Theorem 2.1, necessity direction. -/
theorem jacobi_implies_condition (n : ℕ) (R : Type*) [Field R] (hn : 2 ≤ n)
    (α c : R)
    (hJac : ∀ X Y Z : GElem n R,
      bracket n R α c X (bracket n R α c Y Z)
        + bracket n R α c Y (bracket n R α c Z X)
        + bracket n R α c Z (bracket n R α c X Y) = 0) :
    c * (1 + (n : R) * α) = 1 - α := by
  apply (gamma_eq_one_iff n R α c).mp
  apply gamma_eq_one_of_sector112 n R hn α c
  intro p p' q i
  -- Extract the g1-component of Jacobi on X=(0,p,0), Y=(0,p',0), Z=(0,0,q).
  -- The bracket of two g1 elements is 0, so only the (1,1,2) sector contributes.
  have h := congrFun (congrArg GElem.p (hJac ⟨0, p, 0⟩ ⟨0, p', 0⟩ ⟨0, 0, q⟩)) i
  change (bracket n R α c ⟨0, p, 0⟩ (bracket n R α c ⟨0, p', 0⟩ ⟨0, 0, q⟩)).p i
       + (bracket n R α c ⟨0, p', 0⟩ (bracket n R α c ⟨0, 0, q⟩ ⟨0, p, 0⟩)).p i
       + (bracket n R α c ⟨0, 0, q⟩ (bracket n R α c ⟨0, p, 0⟩ ⟨0, p', 0⟩)).p i = 0 at h
  -- The third term vanishes ([p,p']=0), and the first two give sector_112.
  simp only [bracket, bracket00, act01, act02] at h
  simp [act01_zero, bracket12_zero_right, bracket12_zero_left, act01_neg] at h
  rw [← sector_112 n R α c p p' q i]
  simpa [act01_zero, bracket12_zero_right, bracket12_zero_left, act01_neg] using h

end

end RIA24D
