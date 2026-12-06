import Mathlib
import RIA24D.Algebra.Bracket
import RIA24D.Algebra.Jacobi
import RIA24D.Algebra.Isomorphism
open scoped BigOperators

namespace RIA24D

noncomputable section
variable (n : ℕ) (R : Type*) [Field R]

def shiftA (c : R) (hc : 1 + (n : R) * c ≠ 0) (A : Matrix (Fin n) (Fin n) R) :
    Matrix (Fin n) (Fin n) R :=
  A + (-c / (1 + (n : R) * c) * Matrix.trace A) • (1 : Matrix (Fin n) (Fin n) R)

def traceShift (c : R) (hc : 1 + (n : R) * c ≠ 0) (X : GElem n R) : GElem n R where
  A := shiftA n R c hc X.A
  p := X.p
  q := X.q

lemma shiftA_trace (c : R) (hc : 1 + (n : R) * c ≠ 0) (A) :
    (1 + (n : R) * c) * Matrix.trace (shiftA n R c hc A) = Matrix.trace A := by
  simp [shiftA, Matrix.trace_add, Matrix.trace_smul, Fintype.card_fin]
  field_simp [hc]
  ring

lemma shiftA_trace' (c : R) (hc : 1 + (n : R) * c ≠ 0) (A) :
    Matrix.trace (shiftA n R c hc A) = Matrix.trace A / (1 + (n : R) * c) := by
  apply (eq_div_iff hc).2
  simpa [mul_comm] using shiftA_trace n R c hc A

lemma shiftA_mulVec (c : R) (hc : 1 + (n : R) * c ≠ 0) (A) (v : Fin n → R) (i : Fin n) :
    (shiftA n R c hc A).mulVec v i = A.mulVec v i - (c / (1 + (n : R) * c)) * Matrix.trace A * v i := by
  simp [shiftA, Matrix.add_mulVec, Matrix.smul_mulVec, Fintype.card_fin]
  ring

lemma shiftA_transpose_mulVec (c : R) (hc : 1 + (n : R) * c ≠ 0) (A) (v : Fin n → R) (i : Fin n) :
    (shiftA n R c hc A).transpose.mulVec v i = A.transpose.mulVec v i - (c / (1 + (n : R) * c)) * Matrix.trace A * v i := by
  simp [shiftA, Matrix.transpose_add, Matrix.transpose_smul, Matrix.add_mulVec, Matrix.smul_mulVec, Fintype.card_fin]
  ring

lemma traceShift_add (c : R) (hc : 1 + (n : R) * c ≠ 0) (X Y : GElem n R) :
    traceShift n R c hc (X + Y) = traceShift n R c hc X + traceShift n R c hc Y := by
  ext i j <;> simp [traceShift, shiftA, Matrix.trace_add, add_smul] <;> ring

lemma traceShift_zero (c : R) (hc : 1 + (n : R) * c ≠ 0) :
    traceShift n R c hc (0 : GElem n R) = 0 := by
  ext <;> simp [traceShift, shiftA]

lemma traceShift_injective (c : R) (hc : 1 + (n : R) * c ≠ 0) :
    Function.Injective (traceShift n R c hc) := by
  intro X Y h
  apply GElem.ext
  · have ht0 := congrArg (fun Z => Matrix.trace Z.A) h
    have ht' : Matrix.trace X.A = Matrix.trace Y.A := by
      have hm := congrArg (fun z : R => (1 + (n : R) * c) * z) ht0
      simpa [traceShift, shiftA_trace n R c hc] using hm
    have hA := congrArg (fun Z => Z.A) h
    simpa [traceShift, shiftA, ht'] using hA
  · exact congrArg (fun Z => Z.p) h
  · exact congrArg (fun Z => Z.q) h

lemma trace_bracket12 (c : R) (p q : Fin n → R) :
    Matrix.trace (bracket12 n R c p q) = (1 + (n : R) * c) * dotp n R p q := by
  rw [bracket12_eq_sum n R]
  rw [Matrix.trace_add, Matrix.trace_smul, Matrix.trace_one]
  simp [Matrix.trace, Matrix.diag, rankOne, dotp, nsmul_eq_mul, Fintype.card_fin]
  ring

lemma shiftA_comm (A B : Matrix (Fin n) (Fin n) R) (c : R) (hc) :
    shiftA n R c hc A * shiftA n R c hc B - shiftA n R c hc B * shiftA n R c hc A =
      A * B - B * A := by
  simp [shiftA, mul_add, add_mul, smul_mul_assoc, mul_smul_comm]
  module

lemma traceShift_bracket (α c : R) (hc : 1 + (n : R) * c ≠ 0)
    (hα : α * (1 + (n : R) * c) = 1 - c)
    (X Y : GElem n R) :
    traceShift n R c hc (bracket n R α c X Y) =
      bracket n R 1 0 (traceShift n R c hc X) (traceShift n R c hc Y) := by
  apply GElem.ext
  · -- A component
    ext i j
    change (bracket00 n R X.A Y.A + bracket12 n R c X.p Y.q - bracket12 n R c Y.p X.q +
        (-c / (1 + (n : R) * c) * Matrix.trace (bracket00 n R X.A Y.A + bracket12 n R c X.p Y.q - bracket12 n R c Y.p X.q)) • (1 : Matrix (Fin n) (Fin n) R)) i j =
      (shiftA n R c hc X.A * shiftA n R c hc Y.A - shiftA n R c hc Y.A * shiftA n R c hc X.A +
        bracket12 n R 0 X.p Y.q - bracket12 n R 0 Y.p X.q) i j
    rw [shiftA_comm]
    simp only [bracket00, bracket12, dotp, Pi.add_apply, Pi.sub_apply]
    have htr : Matrix.trace (X.A * Y.A - Y.A * X.A + bracket12 n R c X.p Y.q - bracket12 n R c Y.p X.q) =
        dotp n R X.p Y.q * (1 + (n : R) * c) - dotp n R Y.p X.q * (1 + (n : R) * c) := by
      simp only [Matrix.trace_add, Matrix.trace_sub]
      rw [Matrix.trace_mul_comm]
      rw [trace_bracket12 n R c X.p Y.q, trace_bracket12 n R c Y.p X.q]
      ring
    rw [htr]
    simp [bracket12, dotp]
    have hc' : 1 + c * (n : R) ≠ 0 := by simpa [mul_comm] using hc
    field_simp [hc, hc']
    ring
  · -- p component: use act01 formula
    ext i
    change act01 n R α X.A Y.p i - act01 n R α Y.A X.p i =
      act01 n R 1 (shiftA n R c hc X.A) Y.p i - act01 n R 1 (shiftA n R c hc Y.A) X.p i
    unfold act01
    rw [shiftA_mulVec n R c hc X.A Y.p i, shiftA_mulVec n R c hc Y.A X.p i]
    rw [shiftA_trace' n R c hc X.A, shiftA_trace' n R c hc Y.A]
    have hc' : 1 + c * (n : R) ≠ 0 := by simpa [mul_comm] using hc
    field_simp [hc, hc']
    have hzero : α + α * (n : R) * c + c - 1 = 0 := by linear_combination hα
    ring_nf at hzero ⊢
    linear_combination (Y.p i * X.A.trace - X.p i * Y.A.trace) * hzero
  · -- q component
    ext i
    change act02 n R α X.A Y.q i - act02 n R α Y.A X.q i =
      act02 n R 1 (shiftA n R c hc X.A) Y.q i - act02 n R 1 (shiftA n R c hc Y.A) X.q i
    unfold act02
    rw [shiftA_transpose_mulVec n R c hc X.A Y.q i, shiftA_transpose_mulVec n R c hc Y.A X.q i]
    rw [shiftA_trace' n R c hc X.A, shiftA_trace' n R c hc Y.A]
    have hc' : 1 + c * (n : R) ≠ 0 := by simpa [mul_comm] using hc
    field_simp [hc, hc']
    have hzero : α + α * (n : R) * c + c - 1 = 0 := by linear_combination hα
    ring_nf at hzero ⊢
    linear_combination (X.q i * Y.A.trace - Y.q i * X.A.trace) * hzero

/-- Theorem 2.1, sufficiency: if c(1+nα)=1−α (and 1+nc≠0) then Jacobi holds. -/
theorem jacobi_condition_implies (α c : R) (hc : 1 + (n : R) * c ≠ 0)
    (hcond : c * (1 + (n : R) * α) = 1 - α)
    (X Y Z : GElem n R) :
    bracket n R α c X (bracket n R α c Y Z)
      + bracket n R α c Y (bracket n R α c Z X)
      + bracket n R α c Z (bracket n R α c X Y) = 0 := by
  have hα : α * (1 + (n : R) * c) = 1 - c := by linear_combination hcond
  apply traceShift_injective n R c hc
  rw [traceShift_add n R c hc, traceShift_add n R c hc, traceShift_zero n R c hc]
  simp_rw [traceShift_bracket n R α c hc hα]
  exact jacobi_10 n R (traceShift n R c hc X) (traceShift n R c hc Y) (traceShift n R c hc Z)

end
end RIA24D
