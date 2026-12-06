/-
  RIA24D/Algebra/FullIsomorphism.lean

  Completes Theorem 2.3 for the whole Jacobi locus.

  `Sufficiency.lean` shows that the trace shift

      traceShift : g_n → g_n ,   A ↦ A − (c/(1+nc)) tr(A)·1

  is injective and carries the bracket of (α,c) to the bracket of (1,0).
  That is half of an isomorphism.  Here we supply the missing half:

    • `unshiftA` / `traceUnshift`: the explicit inverse, A ↦ A + c·tr(A)·1
      (no division, so it needs no `1 + n c ≠ 0` hypothesis);
    • `traceShift_bijective`: the trace shift is a bijection;
    • `bracket_isomorphic_on_jacobi_locus`: for every (α,c) on the Jacobi locus
      α(1+nc) = 1−c, the algebra (g_n, bracket_{α,c}) is isomorphic to
      (g_n, bracket_{1,0});
    • `iso_to_sl_on_jacobi_locus`: composing with `blockMap`, every such algebra
      is isomorphic to sl(n+1) — injective, onto the traceless matrices, and
      carrying the bracket to the matrix commutator.

  Together with `Boundary.lean` (which shows that on a characteristic-zero
  field the Jacobi condition already implies 1 + n c ≠ 0) this covers every
  admissible parameter pair.
-/
import Mathlib
import RIA24D.Algebra.Bracket
import RIA24D.Algebra.Sufficiency
import RIA24D.Algebra.Isomorphism

open scoped BigOperators

namespace RIA24D

noncomputable section
variable (n : ℕ) (R : Type*) [Field R]

/-! ---------------------------------------------------------------------------
    The explicit inverse of the trace shift
    --------------------------------------------------------------------------- -/

/-- The inverse of `shiftA`: add back `c · tr(B) · 1`.  Note that no division
    occurs, so this is defined for every `c`. -/
def unshiftA (c : R) (B : Matrix (Fin n) (Fin n) R) : Matrix (Fin n) (Fin n) R :=
  B + (c * Matrix.trace B) • (1 : Matrix (Fin n) (Fin n) R)

/-- The inverse of `traceShift`. -/
def traceUnshift (c : R) (X : GElem n R) : GElem n R where
  A := unshiftA n R c X.A
  p := X.p
  q := X.q

lemma unshiftA_trace (c : R) (B : Matrix (Fin n) (Fin n) R) :
    Matrix.trace (unshiftA n R c B) = (1 + (n : R) * c) * Matrix.trace B := by
  simp [unshiftA, Matrix.trace_add, Matrix.trace_smul, Fintype.card_fin]
  ring

lemma shiftA_unshiftA (c : R) (hc : 1 + (n : R) * c ≠ 0)
    (B : Matrix (Fin n) (Fin n) R) :
    shiftA n R c hc (unshiftA n R c B) = B := by
  have hc' : 1 + c * (n : R) ≠ 0 := by simpa [mul_comm] using hc
  ext i j
  simp [shiftA, unshiftA, Matrix.trace_add, Matrix.trace_smul, Fintype.card_fin]
  field_simp [hc, hc']
  ring

lemma unshiftA_shiftA (c : R) (hc : 1 + (n : R) * c ≠ 0)
    (A : Matrix (Fin n) (Fin n) R) :
    unshiftA n R c (shiftA n R c hc A) = A := by
  have hc' : 1 + c * (n : R) ≠ 0 := by simpa [mul_comm] using hc
  ext i j
  simp [shiftA, unshiftA, Matrix.trace_add, Matrix.trace_smul, Fintype.card_fin]
  field_simp [hc, hc']
  ring

lemma traceShift_traceUnshift (c : R) (hc : 1 + (n : R) * c ≠ 0) (X : GElem n R) :
    traceShift n R c hc (traceUnshift n R c X) = X := by
  apply GElem.ext
  · exact shiftA_unshiftA n R c hc X.A
  · rfl
  · rfl

lemma traceUnshift_traceShift (c : R) (hc : 1 + (n : R) * c ≠ 0) (X : GElem n R) :
    traceUnshift n R c (traceShift n R c hc X) = X := by
  apply GElem.ext
  · exact unshiftA_shiftA n R c hc X.A
  · rfl
  · rfl

/-! ---------------------------------------------------------------------------
    The trace shift is a bijection
    --------------------------------------------------------------------------- -/

theorem traceShift_surjective (c : R) (hc : 1 + (n : R) * c ≠ 0) :
    Function.Surjective (traceShift n R c hc) :=
  fun Y => ⟨traceUnshift n R c Y, traceShift_traceUnshift n R c hc Y⟩

theorem traceShift_bijective (c : R) (hc : 1 + (n : R) * c ≠ 0) :
    Function.Bijective (traceShift n R c hc) :=
  ⟨traceShift_injective n R c hc, traceShift_surjective n R c hc⟩

/-! ---------------------------------------------------------------------------
    Every algebra on the Jacobi locus is isomorphic to sl(n+1)
    --------------------------------------------------------------------------- -/

/-- For every `(α,c)` on the Jacobi locus `α(1+nc) = 1−c`, the trace shift is a
    bijection carrying `bracket_{α,c}` to `bracket_{1,0}`. -/
theorem bracket_isomorphic_on_jacobi_locus (α c : R) (hc : 1 + (n : R) * c ≠ 0)
    (hα : α * (1 + (n : R) * c) = 1 - c) :
    Function.Bijective (traceShift n R c hc) ∧
    (∀ X Y : GElem n R, traceShift n R c hc (bracket n R α c X Y) =
      bracket n R 1 0 (traceShift n R c hc X) (traceShift n R c hc Y)) :=
  ⟨traceShift_bijective n R c hc, fun X Y => traceShift_bracket n R α c hc hα X Y⟩

/-- **Theorem 2.3, full form.**  Composing the trace shift with the block map,
    every algebra on the Jacobi locus is isomorphic to `sl(n+1)`: the composite
    is injective, onto the traceless matrices, and carries the bracket to the
    matrix commutator. -/
theorem iso_to_sl_on_jacobi_locus (α c : R) (hc : 1 + (n : R) * c ≠ 0)
    (hα : α * (1 + (n : R) * c) = 1 - c) :
    Function.Injective (fun Z => blockMap n R (traceShift n R c hc Z)) ∧
    (∀ M : Matrix (Fin (n+1)) (Fin (n+1)) R, Matrix.trace M = 0 →
      ∃ Z : GElem n R, blockMap n R (traceShift n R c hc Z) = M) ∧
    (∀ X Y : GElem n R,
      blockMap n R (traceShift n R c hc (bracket n R α c X Y)) =
        blockMap n R (traceShift n R c hc X) * blockMap n R (traceShift n R c hc Y) -
        blockMap n R (traceShift n R c hc Y) * blockMap n R (traceShift n R c hc X)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro X Y h
    exact traceShift_injective n R c hc (blockMap_injective n R h)
  · intro M hM
    obtain ⟨Y, rfl⟩ := blockMap_surjective n R M hM
    exact ⟨traceUnshift n R c Y, by rw [traceShift_traceUnshift n R c hc Y]⟩
  · intro X Y
    rw [traceShift_bracket n R α c hc hα, blockMap_bracket]

end

end RIA24D
