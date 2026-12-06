/-
  RIA24D/Algebra/Bracket.lean

  The one-parameter family of graded brackets of Section 2 of
  "Complete Closure of the Open Problems" (the 24D companion note).

  For a natural number n and a commutative ring R we set

      g_n = g0 ⊕ g1 ⊕ g2 ,   g0 = u(n) (n×n matrices over R),
                              g1 = R^n  (psi),  g2 = R^n  (chi).

  On triples (A, psi, chi) the bracket with parameters (α, c) is

      [A,B]     = AB − BA
      [A,psi]   = A psi + α tr(A) psi
      [A,chi]   = −Aᵀ chi − α tr(A) chi
      [psi,chi] = psi chiᵀ + c (psi·chi) 1_n
      [psi,psi'] = [chi,chi'] = 0

  extended to all of g_n by graded skew-symmetry and bilinearity.
-/
import Mathlib

namespace RIA24D

/-- An element of g_n = u(n) ⊕ R^n ⊕ R^n. -/
structure GElem (n : ℕ) (R : Type*) where
  A : Matrix (Fin n) (Fin n) R
  p : Fin n → R
  q : Fin n → R

namespace GElem

variable (n : ℕ) (R : Type*) [CommRing R]

instance : Zero (GElem n R) where zero := ⟨0, 0, 0⟩
instance : Add (GElem n R) where
  add X Y := ⟨X.A + Y.A, X.p + Y.p, X.q + Y.q⟩
instance : Neg (GElem n R) where
  neg X := ⟨-X.A, -X.p, -X.q⟩
instance : Sub (GElem n R) where
  sub X Y := ⟨X.A - Y.A, X.p - Y.p, X.q - Y.q⟩

@[simp] theorem add_A (X Y : GElem n R) : (X + Y).A = X.A + Y.A := rfl
@[simp] theorem add_p (X Y : GElem n R) : (X + Y).p = X.p + Y.p := rfl
@[simp] theorem add_q (X Y : GElem n R) : (X + Y).q = X.q + Y.q := rfl
@[simp] theorem zero_A : (0 : GElem n R).A = 0 := rfl
@[simp] theorem zero_p : (0 : GElem n R).p = 0 := rfl
@[simp] theorem zero_q : (0 : GElem n R).q = 0 := rfl

@[ext] theorem ext {X Y : GElem n R}
    (hA : X.A = Y.A) (hp : X.p = Y.p) (hq : X.q = Y.q) : X = Y := by
  cases X; cases Y; simp_all

end GElem

/-- The g0-g0 bracket is the matrix commutator. -/
def bracket00 (n : ℕ) (R : Type*) [CommRing R]
    (A B : Matrix (Fin n) (Fin n) R) : Matrix (Fin n) (Fin n) R := A * B - B * A

/-- The dot product psi·chi. -/
def dotp (n : ℕ) (R : Type*) [CommRing R] (p q : Fin n → R) : R := ∑ i, p i * q i

/-- The action of g0 on g1:  A psi + α tr(A) psi. -/
def act01 (n : ℕ) (R : Type*) [CommRing R] (α : R)
    (A : Matrix (Fin n) (Fin n) R) (p : Fin n → R) : Fin n → R :=
  fun i => (A.mulVec p) i + α * Matrix.trace A * p i

/-- The action of g0 on g2:  −Aᵀ chi − α tr(A) chi. -/
def act02 (n : ℕ) (R : Type*) [CommRing R] (α : R)
    (A : Matrix (Fin n) (Fin n) R) (q : Fin n → R) : Fin n → R :=
  fun i => -(A.transpose.mulVec q) i - α * Matrix.trace A * q i

/-- The rank-one matrix psi chiᵀ. -/
def rankOne (n : ℕ) (R : Type*) [CommRing R] (p q : Fin n → R) : Matrix (Fin n) (Fin n) R :=
  fun i j => p i * q j

/-- The g1-g2 bracket lands in g0:  psi chiᵀ + c (psi·chi) 1. -/
def bracket12 (n : ℕ) (R : Type*) [CommRing R] (c : R)
    (p q : Fin n → R) : Matrix (Fin n) (Fin n) R :=
  fun i j => p i * q j + (c * dotp n R p q) * (1 : Matrix (Fin n) (Fin n) R) i j

/-- γ = c + α(1 + n c): the parameter controlling the Jacobi identity. -/
def gamma (n : ℕ) (R : Type*) [CommRing R] (α c : R) : R := c + α * (1 + (n : R) * c)

/-- The full bracket on g_n. -/
def bracket (n : ℕ) (R : Type*) [CommRing R] (α c : R)
    (X Y : GElem n R) : GElem n R where
  A := bracket00 n R X.A Y.A + bracket12 n R c X.p Y.q - bracket12 n R c Y.p X.q
  p := act01 n R α X.A Y.p - act01 n R α Y.A X.p
  q := act02 n R α X.A Y.q - act02 n R α Y.A X.q

end RIA24D
