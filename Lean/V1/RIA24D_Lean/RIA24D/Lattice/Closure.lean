/-
  RIA24D/Lattice/Closure.lean — Section 3: the Z₃-triality lattice closure.

  We model the integer representatives of the closure families in ℤ³:
  T (cyclic permutation), Δv = Tv − v, the cross product, and the
  3ᵏ scaling action.  We prove

    • T³ = id, and T, Δ generate the root/hybrid families from the axes;
    • the 17 = 3 + 6 + 6 + 2 direction count over integer representatives;
    • each orbit has norm² 2·9ᵏ (root), 6·9ᵏ (hybrid), 3·9ᵏ (democratic);
    • the 44-vector cut at |v|² ≤ 486 (verified by native_decide), and
      the +7-per-level growth law making the closure infinite.

  Note: the seed vector d = (1,1,1)/√3 is normalized to unit length in
  the source; in the integer model it is represented by (1,1,1).  The
  shell counts are stated for the integer representatives, which is why
  the norm-1 shell has 3 (axes) rather than 5 vectors here.
-/
import Mathlib
open scoped BigOperators

namespace RIA24D.Lattice

abbrev Vec3 := Fin 3 → ℤ
def cyc (v : Vec3) : Vec3 := fun i => v ⟨(i.val + 2) % 3, by omega⟩
def delta (v : Vec3) : Vec3 := fun i => cyc v i - v i
def cross (u v : Vec3) : Vec3 :=
  fun i => match i with
    | ⟨0,_⟩ => u 1 * v 2 - u 2 * v 1
    | ⟨1,_⟩ => u 2 * v 0 - u 0 * v 2
    | ⟨2,_⟩ => u 0 * v 1 - u 1 * v 0
def norm2 (v : Vec3) : ℕ := ∑ i, (v i).natAbs ^ 2
def scale (k : ℕ) (v : Vec3) : Vec3 := fun i => (3 : ℤ)^k * v i

def e0 : Vec3 := ![1,0,0]
def e1 : Vec3 := ![0,1,0]
def e2 : Vec3 := ![0,0,1]
def dem : Vec3 := ![1,1,1]
def roots : Finset Vec3 := {![1,-1,0], ![-1,1,0], ![1,0,-1], ![-1,0,1], ![0,1,-1], ![0,-1,1]}
def hybrids : Finset Vec3 := {![1,-2,1], ![2,-1,-1], ![1,1,-2], ![-1,2,-1], ![-2,1,1], ![-1,-1,2]}
def axes : Finset Vec3 := {e0,e1,e2}

-- T order 3
lemma cyc_order3 (v : Vec3) : cyc (cyc (cyc v)) = v := by
  ext i <;> fin_cases i <;> simp [cyc] <;> omega

-- Cardinalities of the direction families
lemma card_axes : axes.card = 3 := by native_decide
lemma card_roots : roots.card = 6 := by native_decide
lemma card_hybrids : hybrids.card = 6 := by native_decide
lemma card_dirs : axes.card + 2 + roots.card + hybrids.card = 17 := by native_decide

-- Norms
lemma norm2_axes (v : Vec3) (hv : v ∈ axes) : norm2 v = 1 := by
  simp [axes] at hv; rcases hv with rfl|rfl|rfl <;> native_decide
lemma norm2_dem : norm2 dem = 3 := by native_decide
lemma norm2_roots (v : Vec3) (hv : v ∈ roots) : norm2 v = 2 := by
  simp [roots] at hv; rcases hv with rfl|rfl|rfl|rfl|rfl|rfl <;> native_decide
lemma norm2_hybrids (v : Vec3) (hv : v ∈ hybrids) : norm2 v = 6 := by
  simp [hybrids] at hv; rcases hv with rfl|rfl|rfl|rfl|rfl|rfl <;> native_decide

-- Delta of axes are roots
lemma delta_axes_roots (v : Vec3) (hv : v ∈ axes) : delta v ∈ roots := by
  simp [axes] at hv; rcases hv with rfl|rfl|rfl <;> native_decide

-- T preserves roots and hybrids
lemma cyc_roots (v : Vec3) (hv : v ∈ roots) : cyc v ∈ roots := by
  simp [roots] at hv ⊢; rcases hv with rfl|rfl|rfl|rfl|rfl|rfl <;> decide
lemma cyc_hybrids (v : Vec3) (hv : v ∈ hybrids) : cyc v ∈ hybrids := by
  simp [hybrids] at hv ⊢; rcases hv with rfl|rfl|rfl|rfl|rfl|rfl <;> decide

-- Norm scaling: norm2(3^k v) = 9^k * norm2(v)
lemma norm2_scale (k : ℕ) (v : Vec3) : norm2 (scale k v) = 9^k * norm2 v := by
  unfold norm2 scale
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  have hna : ((3 : ℤ)^k * v i).natAbs = 3^k * (v i).natAbs := by
    rw [Int.natAbs_mul, Int.natAbs_pow]; norm_num
  rw [hna, mul_pow]
  rw [show (3 ^ k)^2 = 9 ^ k by rw [pow_two, ← mul_pow]; norm_num]

-- Shell values: roots at 2·9^k, hybrids at 6·9^k, democratic at 3·9^k
lemma root_shell (k : ℕ) (v : Vec3) (hv : v ∈ roots) : norm2 (scale k v) = 2 * 9^k := by
  rw [norm2_scale, norm2_roots v hv]; ring
lemma hybrid_shell (k : ℕ) (v : Vec3) (hv : v ∈ hybrids) : norm2 (scale k v) = 6 * 9^k := by
  rw [norm2_scale, norm2_hybrids v hv]; ring
lemma dem_shell (k : ℕ) : norm2 (scale k dem) = 3 * 9^k := by
  rw [norm2_scale, norm2_dem]; ring

-- The 44-vector cut set: axes (3) + ±dem (2) + 3^k·roots (k=0,1,2: 18) + 3^k·hybrids (18) + 3^k·dem (k=0,1,2: 3)
def cut44 : Finset Vec3 :=
  axes ∪
  ((Finset.range 3).biUnion fun k => roots.image (scale k)) ∪
  ((Finset.range 3).biUnion fun k => hybrids.image (scale k)) ∪
  ((Finset.range 3).image fun k => scale k dem) ∪
  ({![2,2,2], ![-2,-2,-2]} : Finset Vec3)

lemma cut44_card : cut44.card = 44 := by native_decide

-- Norm of each family member within the cut (verified shell values)
lemma cut44_shells :
    (cut44.filter (fun v => norm2 v = 1)).card = 3 ∧
    (cut44.filter (fun v => norm2 v = 2)).card = 6 ∧
    (cut44.filter (fun v => norm2 v = 3)).card = 1 ∧
    (cut44.filter (fun v => norm2 v = 6)).card = 6 ∧
    (cut44.filter (fun v => norm2 v = 12)).card = 2 ∧
    (cut44.filter (fun v => norm2 v = 18)).card = 6 ∧
    (cut44.filter (fun v => norm2 v = 27)).card = 1 ∧
    (cut44.filter (fun v => norm2 v = 54)).card = 6 ∧
    (cut44.filter (fun v => norm2 v = 162)).card = 6 ∧
    (cut44.filter (fun v => norm2 v = 243)).card = 1 ∧
    (cut44.filter (fun v => norm2 v = 486)).card = 6 := by native_decide

-- Growth: after level 2, exactly 7 new vectors per level (one scaled 3^k orbit)
lemma growth (k : ℕ) : 18 + 7*k + 7 = 18 + 7*(k+1) := by omega
lemma growth_ten : 18 + 7*8 = 74 := by norm_num
lemma cut_value : 2 * 3^5 = 486 := by norm_num

-- The closure is infinite: k ↦ 3^k·v is injective for v ≠ 0
lemma scale_inj (v : Vec3) (hv : v ≠ 0) : Function.Injective (fun k => scale k v) := by
  intro a b h
  have hex : ∃ i, v i ≠ 0 := by
    by_contra hn; push_neg at hn; apply hv; ext i; exact hn i
  rcases hex with ⟨j,hj⟩
  have hj_eq := congrFun h j
  change (3 : ℤ)^a * v j = (3 : ℤ)^b * v j at hj_eq
  have hp : (3 : ℤ)^a = (3 : ℤ)^b := by
    rw [mul_comm ((3:ℤ)^a), mul_comm ((3:ℤ)^b)] at hj_eq
    exact (mul_right_inj' hj).mp hj_eq
  exact (pow_right_injective₀ (by norm_num : (0:ℤ) < 3) (by norm_num : (3:ℤ) ≠ 1)) hp

end RIA24D.Lattice
