/-
  RIA24D/Algebra/Grading.lean

  The Z₃ grading of g_n = g0 ⊕ g1 ⊕ g2 (Section 2 of the 24D companion note).

  The bracket of `Bracket.lean` is built from three pieces, and this module
  exhibits the grading explicitly:

      deg g0 = 0 ,   deg g1 = 1 ,   deg g2 = 2   (in ZMod 3).

  We provide

    • the three homogeneous embeddings `ofA` / `ofP` / `ofQ`;
    • the direct-sum decomposition `GElem n R = g0 ⊕ g1 ⊕ g2`;
    • the full 3 × 3 table of brackets between homogeneous components,
      showing that the bracket of degree `d` and degree `e` lands in
      degree `d + e`;
    • skew-symmetry of the bracket;
    • `bracket_graded`: the defining property of a Z₃-graded Lie algebra,
      proved for all `d e : ZMod 3` at once (the sum `d + e` is taken in
      `ZMod 3`, so the degrees wrap around automatically).

  Combined with `jacobi_condition_implies` (Jacobi identity) this turns
  (g_n, bracket) into a genuine Z₃-graded Lie algebra whenever
  c (1 + n α) = 1 − α.

  At n = 4 the Z-degree content of sl(5) is (1, 1, 1, 1, −4), whose reduction
  modulo 3 is exactly this grading.
-/
import Mathlib
import RIA24D.Algebra.Bracket

set_option linter.unusedSimpArgs false

namespace RIA24D

namespace Grading

section Grading

variable (n : ℕ) (R : Type*) [CommRing R]

/-! ---------------------------------------------------------------------------
    Component lemmas for negation and subtraction (used by skew-symmetry)
    --------------------------------------------------------------------------- -/

@[simp] theorem neg_A (X : GElem n R) : (-X).A = -X.A := rfl
@[simp] theorem neg_p (X : GElem n R) : (-X).p = -X.p := rfl
@[simp] theorem neg_q (X : GElem n R) : (-X).q = -X.q := rfl

@[simp] theorem sub_A (X Y : GElem n R) : (X - Y).A = X.A - Y.A := rfl
@[simp] theorem sub_p (X Y : GElem n R) : (X - Y).p = X.p - Y.p := rfl
@[simp] theorem sub_q (X Y : GElem n R) : (X - Y).q = X.q - Y.q := rfl

/-! ---------------------------------------------------------------------------
    The three homogeneous embeddings
    --------------------------------------------------------------------------- -/

/-- The homogeneous embedding of g0 = u(n), of degree 0. -/
def ofA (A : Matrix (Fin n) (Fin n) R) : GElem n R := ⟨A, 0, 0⟩

/-- The homogeneous embedding of g1 = Rⁿ, of degree 1. -/
def ofP (p : Fin n → R) : GElem n R := ⟨0, p, 0⟩

/-- The homogeneous embedding of g2 = Rⁿ, of degree 2. -/
def ofQ (q : Fin n → R) : GElem n R := ⟨0, 0, q⟩

@[simp] theorem ofA_A (A : Matrix (Fin n) (Fin n) R) : (ofA n R A).A = A := rfl
@[simp] theorem ofA_p (A : Matrix (Fin n) (Fin n) R) : (ofA n R A).p = 0 := rfl
@[simp] theorem ofA_q (A : Matrix (Fin n) (Fin n) R) : (ofA n R A).q = 0 := rfl

@[simp] theorem ofP_A (p : Fin n → R) : (ofP n R p).A = 0 := rfl
@[simp] theorem ofP_p (p : Fin n → R) : (ofP n R p).p = p := rfl
@[simp] theorem ofP_q (p : Fin n → R) : (ofP n R p).q = 0 := rfl

@[simp] theorem ofQ_A (q : Fin n → R) : (ofQ n R q).A = 0 := rfl
@[simp] theorem ofQ_p (q : Fin n → R) : (ofQ n R q).p = 0 := rfl
@[simp] theorem ofQ_q (q : Fin n → R) : (ofQ n R q).q = q := rfl

theorem ofA_injective : Function.Injective (ofA n R) := by
  intro A B h
  have hA := congrArg GElem.A h
  simpa using hA

theorem ofP_injective : Function.Injective (ofP n R) := by
  intro p p' h
  have hp := congrArg GElem.p h
  simpa using hp

theorem ofQ_injective : Function.Injective (ofQ n R) := by
  intro q q' h
  have hq := congrArg GElem.q h
  simpa using hq

/-! ---------------------------------------------------------------------------
    The direct-sum decomposition  g_n = g0 ⊕ g1 ⊕ g2
    --------------------------------------------------------------------------- -/

/-- Every element splits as the sum of its three homogeneous components. -/
theorem decompose (X : GElem n R) :
    ofA n R X.A + ofP n R X.p + ofQ n R X.q = X := by
  ext <;> simp

/-- The splitting is unique. -/
theorem decompose_unique {X : GElem n R} {A : Matrix (Fin n) (Fin n) R}
    {p q : Fin n → R} (h : ofA n R A + ofP n R p + ofQ n R q = X) :
    A = X.A ∧ p = X.p ∧ q = X.q := by
  have hA := congrArg GElem.A h
  have hp := congrArg GElem.p h
  have hq := congrArg GElem.q h
  simp at hA hp hq
  exact ⟨hA, hp, hq⟩

/-- The summands intersect trivially: g0 ∩ g1 = 0. -/
theorem ofA_eq_ofP {A : Matrix (Fin n) (Fin n) R} {p : Fin n → R}
    (h : ofA n R A = ofP n R p) : A = 0 ∧ p = 0 := by
  have hA := congrArg GElem.A h
  have hp := congrArg GElem.p h
  simp at hA hp
  exact ⟨hA, hp.symm⟩

/-- The summands intersect trivially: g1 ∩ g2 = 0. -/
theorem ofP_eq_ofQ {p q : Fin n → R}
    (h : ofP n R p = ofQ n R q) : p = 0 ∧ q = 0 := by
  have hp := congrArg GElem.p h
  have hq := congrArg GElem.q h
  simp at hp hq
  exact ⟨hp, hq.symm⟩

/-! ---------------------------------------------------------------------------
    The 3 × 3 table of brackets between homogeneous components
    --------------------------------------------------------------------------- -/

theorem bracket_ofA_ofA (α c : R) (A B : Matrix (Fin n) (Fin n) R) :
    bracket n R α c (ofA n R A) (ofA n R B) = ofA n R (bracket00 n R A B) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofA_ofP (α c : R) (A : Matrix (Fin n) (Fin n) R) (p : Fin n → R) :
    bracket n R α c (ofA n R A) (ofP n R p) = ofP n R (act01 n R α A p) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofA_ofQ (α c : R) (A : Matrix (Fin n) (Fin n) R) (q : Fin n → R) :
    bracket n R α c (ofA n R A) (ofQ n R q) = ofQ n R (act02 n R α A q) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofP_ofA (α c : R) (p : Fin n → R) (B : Matrix (Fin n) (Fin n) R) :
    bracket n R α c (ofP n R p) (ofA n R B) = ofP n R (-act01 n R α B p) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofP_ofP (α c : R) (p p' : Fin n → R) :
    bracket n R α c (ofP n R p) (ofP n R p') = 0 := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofP_ofQ (α c : R) (p q : Fin n → R) :
    bracket n R α c (ofP n R p) (ofQ n R q) = ofA n R (bracket12 n R c p q) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofQ_ofA (α c : R) (q : Fin n → R) (B : Matrix (Fin n) (Fin n) R) :
    bracket n R α c (ofQ n R q) (ofA n R B) = ofQ n R (-act02 n R α B q) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofQ_ofP (α c : R) (q p : Fin n → R) :
    bracket n R α c (ofQ n R q) (ofP n R p) = ofA n R (-bracket12 n R c p q) := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

theorem bracket_ofQ_ofQ (α c : R) (q q' : Fin n → R) :
    bracket n R α c (ofQ n R q) (ofQ n R q') = 0 := by
  ext <;> simp [bracket, bracket00, bracket12, act01, act02, dotp]

/-! ---------------------------------------------------------------------------
    Skew-symmetry
    --------------------------------------------------------------------------- -/

/-- The bracket is skew-symmetric. -/
theorem bracket_skew (α c : R) (X Y : GElem n R) :
    bracket n R α c X Y = -bracket n R α c Y X := by
  ext
  · simp [bracket, bracket00]
    abel
  · simp [bracket, act01]
  · simp [bracket, act02]

/-! ---------------------------------------------------------------------------
    The Z₃ grading
    --------------------------------------------------------------------------- -/

/-- `X` is homogeneous of Z₃-degree `d`. -/
def Homogeneous (d : ZMod 3) (X : GElem n R) : Prop :=
  (d = 0 ∧ X.p = 0 ∧ X.q = 0) ∨
  (d = 1 ∧ X.A = 0 ∧ X.q = 0) ∨
  (d = 2 ∧ X.A = 0 ∧ X.p = 0)

theorem ofA_homogeneous (A : Matrix (Fin n) (Fin n) R) :
    Homogeneous n R 0 (ofA n R A) := Or.inl ⟨rfl, rfl, rfl⟩

theorem ofP_homogeneous (p : Fin n → R) :
    Homogeneous n R 1 (ofP n R p) := Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)

theorem ofQ_homogeneous (q : Fin n → R) :
    Homogeneous n R 2 (ofQ n R q) := Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

/-- Every element of `ZMod 3` is one of `0, 1, 2`. -/
theorem zmod3_cases (d : ZMod 3) : d = 0 ∨ d = 1 ∨ d = 2 := by
  have hmem : d ∈ (Finset.univ : Finset (ZMod 3)) := Finset.mem_univ d
  have huniv : (Finset.univ : Finset (ZMod 3)) = {0, 1, 2} := by decide
  rw [huniv] at hmem
  simpa using hmem

/-- The zero element is homogeneous of every degree. -/
theorem zero_homogeneous (d : ZMod 3) : Homogeneous n R d 0 := by
  rcases zmod3_cases d with rfl | rfl | rfl
  · left; simp
  · right; left; simp
  · right; right; simp

/-- **The grading property.**  The bracket of a degree-`d` element and a
    degree-`e` element has degree `d + e` (sum taken in `ZMod 3`). -/
theorem bracket_graded (α c : R) {d e : ZMod 3} {X Y : GElem n R}
    (hX : Homogeneous n R d X) (hY : Homogeneous n R e Y) :
    Homogeneous n R (d + e) (bracket n R α c X Y) := by
  have h11 : (1 : ZMod 3) + 1 = 2 := by decide
  have h22 : (2 : ZMod 3) + 2 = 1 := by decide
  have h12 : (1 : ZMod 3) + 2 = 0 := by decide
  have h21 : (2 : ZMod 3) + 1 = 0 := by decide
  rcases hX with ⟨rfl, hp, hq⟩ | ⟨rfl, hA, hq⟩ | ⟨rfl, hA, hp⟩ <;>
  rcases hY with ⟨rfl, hp', hq'⟩ | ⟨rfl, hA', hq'⟩ | ⟨rfl, hA', hp'⟩
  · -- (0,0)
    have hX' : X = ofA n R X.A := by ext <;> simp [hp, hq]
    have hY' : Y = ofA n R Y.A := by ext <;> simp [hp', hq']
    rw [hX', hY', bracket_ofA_ofA, zero_add]
    exact ofA_homogeneous n R _
  · -- (0,1)
    have hX' : X = ofA n R X.A := by ext <;> simp [hp, hq]
    have hY' : Y = ofP n R Y.p := by ext <;> simp [hA', hq']
    rw [hX', hY', bracket_ofA_ofP, zero_add]
    exact ofP_homogeneous n R _
  · -- (0,2)
    have hX' : X = ofA n R X.A := by ext <;> simp [hp, hq]
    have hY' : Y = ofQ n R Y.q := by ext <;> simp [hA', hp']
    rw [hX', hY', bracket_ofA_ofQ, zero_add]
    exact ofQ_homogeneous n R _
  · -- (1,0)
    have hX' : X = ofP n R X.p := by ext <;> simp [hA, hq]
    have hY' : Y = ofA n R Y.A := by ext <;> simp [hp', hq']
    rw [hX', hY', bracket_ofP_ofA, add_zero]
    exact ofP_homogeneous n R _
  · -- (1,1)
    have hX' : X = ofP n R X.p := by ext <;> simp [hA, hq]
    have hY' : Y = ofP n R Y.p := by ext <;> simp [hA', hq']
    rw [hX', hY', bracket_ofP_ofP, h11]
    exact zero_homogeneous n R 2
  · -- (1,2)
    have hX' : X = ofP n R X.p := by ext <;> simp [hA, hq]
    have hY' : Y = ofQ n R Y.q := by ext <;> simp [hA', hp']
    rw [hX', hY', bracket_ofP_ofQ, h12]
    exact ofA_homogeneous n R _
  · -- (2,0)
    have hX' : X = ofQ n R X.q := by ext <;> simp [hA, hp]
    have hY' : Y = ofA n R Y.A := by ext <;> simp [hp', hq']
    rw [hX', hY', bracket_ofQ_ofA, add_zero]
    exact ofQ_homogeneous n R _
  · -- (2,1)
    have hX' : X = ofQ n R X.q := by ext <;> simp [hA, hp]
    have hY' : Y = ofP n R Y.p := by ext <;> simp [hA', hq']
    rw [hX', hY', bracket_ofQ_ofP, h21]
    exact ofA_homogeneous n R _
  · -- (2,2)
    have hX' : X = ofQ n R X.q := by ext <;> simp [hA, hp]
    have hY' : Y = ofQ n R Y.q := by ext <;> simp [hA', hp']
    rw [hX', hY', bracket_ofQ_ofQ, h22]
    exact zero_homogeneous n R 1

/-- The grading is non-trivial: over a nontrivial ring, for `n ≥ 1` all three
    degrees contain a nonzero element. -/
theorem grading_nontrivial [Nontrivial R] (hn : 1 ≤ n) :
    (∃ X : GElem n R, X ≠ 0 ∧ Homogeneous n R 0 X) ∧
    (∃ X : GElem n R, X ≠ 0 ∧ Homogeneous n R 1 X) ∧
    (∃ X : GElem n R, X ≠ 0 ∧ Homogeneous n R 2 X) := by
  have i : Fin n := ⟨0, by omega⟩
  have hne : (1 : Fin n → R) ≠ 0 := by
    intro h
    have hi := congrFun h i
    simp at hi
  refine ⟨⟨ofA n R 1, ?_, ofA_homogeneous n R 1⟩,
          ⟨ofP n R 1, ?_, ofP_homogeneous n R 1⟩,
          ⟨ofQ n R 1, ?_, ofQ_homogeneous n R 1⟩⟩
  · intro h
    have hA : (1 : Matrix (Fin n) (Fin n) R) = 0 := by
      simpa using congrArg GElem.A h
    have hi := congrArg (fun M => M i i) hA
    simp at hi
  · intro h
    have hp : (1 : Fin n → R) = 0 := by simpa using congrArg GElem.p h
    exact hne hp
  · intro h
    have hq : (1 : Fin n → R) = 0 := by simpa using congrArg GElem.q h
    exact hne hq

end Grading

end Grading

end RIA24D
