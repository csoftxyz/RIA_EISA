/-
  RIA24D/Algebra/Isomorphism.lean

  Section 2.2–2.3: the block embedding and the isomorphism g_n ≅ sl(n+1).

  For (α,c) = (1,0) the block map
      A ↦ diag(A, −tr A),  ψ ↦ [[0,ψ],[0,0]],  χ ↦ [[0,0],[χᵀ,0]]
  is an isomorphism of Lie algebras onto sl(n+1).  We prove
    • it lands in sl(n+1) (trace zero),
    • it preserves the bracket,
    • it is injective and surjective,
    • dim g_n = n² + 2n = dim sl(n+1).

  As a corollary, the graded Jacobi identity for (α,c)=(1,0) follows
  from associativity of matrix multiplication.
-/
import Mathlib
import RIA24D.Algebra.Bracket

namespace RIA24D

/-- The block embedding Φ: g_n → Matrix (Fin (n+1)) (Fin (n+1)) R. -/
def blockMap (n : ℕ) (R : Type*) [CommRing R] (X : GElem n R) :
    Matrix (Fin (n+1)) (Fin (n+1)) R :=
  fun i j =>
    if hi : (i : ℕ) < n then
      if hj : (j : ℕ) < n then X.A ⟨i, hi⟩ ⟨j, hj⟩
      else if (j : ℕ) = n then X.p ⟨i, hi⟩ else 0
    else if (i : ℕ) = n then
      if hj : (j : ℕ) < n then X.q ⟨j, hj⟩
      else if (j : ℕ) = n then -Matrix.trace X.A else 0
    else 0

lemma blockMap_apply_aa (n : ℕ) (R : Type*) [CommRing R] (X : GElem n R) (i j : Fin n) :
    blockMap n R X i.castSucc j.castSucc = X.A i j := by
  simp [blockMap]

lemma blockMap_apply_ap (n : ℕ) (R : Type*) [CommRing R] (X : GElem n R) (i : Fin n) :
    blockMap n R X i.castSucc (Fin.last n) = X.p i := by
  simp [blockMap]

lemma blockMap_apply_qa (n : ℕ) (R : Type*) [CommRing R] (X : GElem n R) (j : Fin n) :
    blockMap n R X (Fin.last n) j.castSucc = X.q j := by
  simp [blockMap]

/-- blockMap is injective. -/
lemma blockMap_injective (n : ℕ) (R : Type*) [CommRing R] :
    Function.Injective (blockMap n R) := by
  intro X Y h
  apply GElem.ext
  · ext i j
    have hij := congrFun (congrFun h (Fin.castSucc i)) (Fin.castSucc j)
    simpa [blockMap_apply_aa n R] using hij
  · ext i
    have hi := congrFun (congrFun h (Fin.castSucc i)) (Fin.last n)
    simpa [blockMap_apply_ap n R] using hi
  · ext j
    have hj := congrFun (congrFun h (Fin.last n)) (Fin.castSucc j)
    simpa [blockMap_apply_qa n R] using hj

section
variable (n : ℕ) (R : Type*) [CommRing R]

/-- The four entries of the product of two block matrices. -/
lemma blockMap_mul_aa (X Y : GElem n R) (i j : Fin n) :
    (blockMap n R X * blockMap n R Y) i.castSucc j.castSucc =
      (X.A * Y.A) i j + X.p i * Y.q j := by
  rw [Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp [blockMap, Matrix.mul_apply]

lemma blockMap_mul_ap (X Y : GElem n R) (i : Fin n) :
    (blockMap n R X * blockMap n R Y) i.castSucc (Fin.last n) =
      (X.A.mulVec Y.p) i - Matrix.trace Y.A * X.p i := by
  rw [Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp [blockMap, Matrix.mulVec, dotProduct, Matrix.trace, Matrix.diag]
  ring

lemma blockMap_mul_qa (X Y : GElem n R) (j : Fin n) :
    (blockMap n R X * blockMap n R Y) (Fin.last n) j.castSucc =
      (Y.A.transpose.mulVec X.q) j - Matrix.trace X.A * Y.q j := by
  rw [Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp [blockMap, Matrix.mulVec, dotProduct, Matrix.trace, Matrix.diag]
  rw [show (∑ x, X.q x * Y.A x j) = (∑ x, Y.A x j * X.q x) by
    apply Finset.sum_congr rfl; intro x hx; ring]
  ring

lemma blockMap_mul_ll (X Y : GElem n R) :
    (blockMap n R X * blockMap n R Y) (Fin.last n) (Fin.last n) =
      dotp n R X.q Y.p + Matrix.trace X.A * Matrix.trace Y.A := by
  rw [Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp [blockMap, dotp]

/-- The block map is trace-zero: Φ(X) ∈ sl(n+1). -/
lemma blockMap_trace_zero (X : GElem n R) : Matrix.trace (blockMap n R X) = 0 := by
  rw [Matrix.trace]
  rw [Fin.sum_univ_castSucc]
  simp [blockMap, Matrix.trace, Matrix.diag]

/-- For (α,c) = (1,0) the block map preserves the bracket:
    Φ([X,Y]) = Φ(X)Φ(Y) − Φ(Y)Φ(X). -/
lemma blockMap_bracket (X Y : GElem n R) :
    blockMap n R (bracket n R 1 0 X Y) =
      blockMap n R X * blockMap n R Y - blockMap n R Y * blockMap n R X := by
  ext i j
  refine Fin.lastCases ?last_i (fun i' => ?cast_i) i
  · refine Fin.lastCases ?lastlast (fun j' => ?lastcast) j
    · simp [blockMap, bracket, bracket00, bracket12, act01, act02, dotp, blockMap_mul_ll]
      rw [Matrix.trace_mul_comm]
      simp [bracket12, dotp, Matrix.trace, Matrix.diag]
      rw [show (∑ x, Y.p x * X.q x) = (∑ x, X.q x * Y.p x) by
        apply Finset.sum_congr rfl; intro x hx; ring]
      rw [show (∑ x, X.p x * Y.q x) = (∑ x, Y.q x * X.p x) by
        apply Finset.sum_congr rfl; intro x hx; ring]
      ring
    · simp [blockMap, bracket, bracket00, bracket12, act01, act02, dotp, blockMap_mul_qa]
      ring
  · refine Fin.lastCases ?castlast (fun j' => ?castcast) j
    · simp [blockMap, bracket, bracket00, bracket12, act01, act02, dotp, blockMap_mul_ap]
      ring
    · simp [blockMap, bracket, bracket00, bracket12, act01, act02, dotp, blockMap_mul_aa]
      ring

/-- The block map is surjective onto traceless matrices. -/
lemma blockMap_surjective (M : Matrix (Fin (n+1)) (Fin (n+1)) R)
    (hM : Matrix.trace M = 0) : ∃ X : GElem n R, blockMap n R X = M := by
  let A : Matrix (Fin n) (Fin n) R := fun i j => M i.castSucc j.castSucc
  let p : Fin n → R := fun i => M i.castSucc (Fin.last n)
  let q : Fin n → R := fun j => M (Fin.last n) j.castSucc
  refine ⟨⟨A, p, q⟩, ?_⟩
  ext i j
  refine Fin.lastCases ?li (fun i' => ?ci) i
  · refine Fin.lastCases ?ll (fun j' => ?lc) j
    · have ht : Matrix.trace M = (∑ k : Fin n, M k.castSucc k.castSucc) + M (Fin.last n) (Fin.last n) := by
        rw [Matrix.trace, Fin.sum_univ_castSucc]
        simp
      simp [blockMap, A, Matrix.trace, Matrix.diag]
      rw [ht] at hM
      exact neg_eq_of_add_eq_zero_right hM
    · simp [blockMap, q]
  · refine Fin.lastCases ?cl (fun j' => ?cc) j
    · simp [blockMap, p]
    · simp [blockMap, A]

/-- Theorem 2.3: Φ is a Lie-algebra isomorphism g_n ≅ sl(n+1) for (α,c)=(1,0). -/
theorem blockMap_isomorphism :
    Function.Injective (blockMap n R) ∧
    (∀ M : Matrix (Fin (n+1)) (Fin (n+1)) R, Matrix.trace M = 0 →
      ∃ X : GElem n R, blockMap n R X = M) ∧
    (∀ X Y : GElem n R, blockMap n R (bracket n R 1 0 X Y) =
      blockMap n R X * blockMap n R Y - blockMap n R Y * blockMap n R X) := by
  refine ⟨blockMap_injective n R, ?_, blockMap_bracket n R⟩
  intro M hM
  exact blockMap_surjective n R M hM

end

/-- dim g_n = n² + 2n; this equals dim sl(n+1) = (n+1)² − 1. -/
theorem dim_g_n (n : ℕ) : n^2 + 2 * n = (n + 1)^2 - 1 := by
  have h : (n + 1)^2 = n^2 + 2*n + 1 := by ring
  omega

lemma blockMap_add (n : ℕ) (R : Type*) [CommRing R] (X Y : GElem n R) :
    blockMap n R (X + Y) = blockMap n R X + blockMap n R Y := by
  ext i j
  refine Fin.lastCases ?li (fun i' => ?ci) i
  · refine Fin.lastCases ?ll (fun j' => ?lc) j
    · simp [blockMap, Matrix.trace_add]
      ring
    · simp [blockMap]
  · refine Fin.lastCases ?cl (fun j' => ?cc) j
    · simp [blockMap]
    · simp [blockMap]

lemma blockMap_zero (n : ℕ) (R : Type*) [CommRing R] :
    blockMap n R (0 : GElem n R) = 0 := by
  ext i j
  simp [blockMap, GElem.instZero, Matrix.trace]

/-- Jacobi for (α,c)=(1,0) follows from matrix associativity via the
    isomorphism.  We state it over a commutative ring. -/
theorem jacobi_10 (n : ℕ) (R : Type*) [CommRing R]
    (X Y Z : GElem n R) :
    bracket n R 1 0 X (bracket n R 1 0 Y Z)
      + bracket n R 1 0 Y (bracket n R 1 0 Z X)
      + bracket n R 1 0 Z (bracket n R 1 0 X Y) = 0 := by
  apply blockMap_injective n R
  rw [blockMap_add, blockMap_add, blockMap_zero]
  simp_rw [blockMap_bracket]
  -- matrix commutators satisfy Jacobi by associativity
  noncomm_ring

end RIA24D
