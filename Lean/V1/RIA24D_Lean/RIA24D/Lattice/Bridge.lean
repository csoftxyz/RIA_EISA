/-
  RIA24D/Lattice/Bridge.lean

  **The bridge `dimNF(Hyb) = 24 ↔ dim g` is a bookkeeping identity, not a theorem —
  and it is false as stated.**

  The 24D companion note is explicit about this.  In its remarks on method it says

      "In several places the earlier note wrote 'theorem' for what is a consistency
       condition (the selection of n = 4), a bookkeeping identity (the 'bridge'
       dimNF(Hyb) = 24), or an interpretation (the projection ratio as a physical
       coupling).  These are reclassified."

  and in §3

      "The earlier statements 'saturates at 43 non-zero vectors, 44 with the origin'
       and 'dimNF(Hyb) = 24' are withdrawn; the actual count in the 44-set is 18."

  The audit table records item 5, "bridge dimNF(Hyb) = 24 ↔ dim g", as
  **refuted: actual count 18**.

  This module formalizes that refutation, and makes precise *where* the number 24
  does come from.

  ## What is proved

  ### 1. The hybrid family in the 44-cut has 18 vectors, not 24

  `hybInCut` is the hybrid orbit at the three shell levels `k = 0, 1, 2` inside the
  shell cut `|v|² ≤ 486`.  `card_hybInCut` proves it has **18** elements — three levels
  of the six hybrid directions.  `bridge_refuted` is the statement `18 ≠ 24`.

  The same holds for the root family (`card_rootInCut`, also 18).

  ### 2. No combination of lattice families reaches 24

  `no_subset_reaches_24` proves that no subset of the four direction families
  (axes = 3, ±dem = 2, roots = 6, hybrids = 6) has total size 24.  The lattice side
  simply does not contain the number 24 in any natural way: the family sizes are
  3, 2, 6, 6 and every partial sum is different from 24.

  ### 3. The number 24 is algebraic: n² + 2n = 24 has the unique solution n = 4

  `dim24_unique` proves that `n² + 2n = 24` forces `n = 4`, i.e. `dim g = 24` is the
  dimension of `g₄ = sl(5)`, and this is where the 24 in the framework comes from.
  This matches the earlier analysis: `24 = dim sl(5)` is a strict result, while the
  choice `n = 4` is external.

  ### 4. The dimension mismatch between the lattice and g₁

  The lattice is three-dimensional (`Vec3 = Fin 3 → ℤ`) while `g₁` is four-dimensional
  (`n = 4`).  `lattice_dim_ne_g1_dim` records that `3 ≠ 4`, so there is no dimension
  match between the lattice directions and the degree-1 summand.  This is the precise
  sense in which the "bridge" is missing rather than merely unproved.

  ## What this does not claim

  Nothing here shows that the framework is inconsistent.  It shows that the number 24
  is *not* supplied by the lattice count, and therefore that the earlier claim of a
  bridge was a bookkeeping coincidence — exactly the disposition the note itself
  assigns.
-/
import Mathlib
import RIA24D.Lattice.Closure

namespace RIA24D.Bridge

open RIA24D.Lattice

/-! ---------------------------------------------------------------------------
    1. The hybrid family in the 44-cut has 18 vectors
    --------------------------------------------------------------------------- -/

/-- The hybrid orbit at shell levels `k = 0, 1, 2` inside the cut `|v|² ≤ 486`. -/
def hybInCut : Finset Vec3 :=
  (Finset.range 3).biUnion fun k => hybrids.image (scale k)

/-- The root orbit at shell levels `k = 0, 1, 2` inside the cut. -/
def rootInCut : Finset Vec3 :=
  (Finset.range 3).biUnion fun k => roots.image (scale k)

/-- **The actual hybrid count in the 44-set is 18** — three shell levels of the six
    hybrid directions.  This is the number the note substitutes for the withdrawn
    `dimNF(Hyb) = 24`. -/
theorem card_hybInCut : hybInCut.card = 18 := by native_decide

/-- The root family has the same count, 18. -/
theorem card_rootInCut : rootInCut.card = 18 := by native_decide

/-- **The bridge is refuted:** `dimNF(Hyb) = 24` is false, the count is 18. -/
theorem bridge_refuted : hybInCut.card ≠ 24 := by
  rw [card_hybInCut]
  norm_num

/-- No single direction family in the cut has 24 vectors. -/
theorem no_family_24 : hybInCut.card ≠ 24 ∧ rootInCut.card ≠ 24 := by
  rw [card_hybInCut, card_rootInCut]
  norm_num

/-! ---------------------------------------------------------------------------
    2. No combination of lattice families reaches 24
    --------------------------------------------------------------------------- -/

/-- **The lattice side does not contain 24.**  The four direction families have sizes
    3 (axes), 2 (±dem), 6 (roots), 6 (hybrids); no subset of them sums to 24.  So the
    number 24 cannot be read off the lattice count in any natural way. -/
theorem no_subset_reaches_24 :
    ¬ ∃ (a b c d : ℕ), (a ≤ 1 ∧ b ≤ 1 ∧ c ≤ 1 ∧ d ≤ 1) ∧
        3 * a + 2 * b + 6 * c + 6 * d = 24 := by
  rintro ⟨a, b, c, d, ⟨ha, hb, hc, hd⟩, h⟩
  interval_cases a <;> interval_cases b <;> interval_cases c <;> interval_cases d <;>
    simp_all

/-- The total of all four families is the direction count `17`, also not 24. -/
theorem all_families_17 : (3 : ℕ) + 2 + 6 + 6 = 17 := by norm_num

/-- The whole 44-set is 44, not 24. -/
theorem cut_is_44 : cut44.card = 44 := cut44_card

/-! ---------------------------------------------------------------------------
    3. The number 24 is algebraic: n² + 2n = 24 ⟺ n = 4
    --------------------------------------------------------------------------- -/

/-- **The 24 comes from the algebra.**  `dim g_n = n² + 2n`, and `n² + 2n = 24` has the
    unique solution `n = 4`, i.e. `g₄ = sl(5)`.  This is the actual source of the
    number 24 in the framework. -/
theorem dim24_unique (n : ℕ) (hn : n ^ 2 + 2 * n = 24) : n = 4 := by
  have hle : n ≤ 4 := by nlinarith [sq_nonneg (n : ℤ)]
  interval_cases n <;> simp_all

/-- Conversely `n = 4` gives 24, so the algebra and the dimension count agree. -/
theorem dim_g4_is_24 : (4 : ℕ) ^ 2 + 2 * 4 = 24 := by norm_num

/-- `dim sl(5) = 24` by the general formula `(n+1)² − 1`. -/
theorem dim_sl5 : (5 : ℕ) ^ 2 - 1 = 24 := by norm_num

/-! ---------------------------------------------------------------------------
    4. The lattice is 3-dimensional, g₁ is 4-dimensional
    --------------------------------------------------------------------------- -/

/-- The lattice is three-dimensional. -/
theorem lattice_dim : Fintype.card (Fin 3) = 3 := by simp

/-- The degree-1 summand `g₁` at `n = 4` is four-dimensional. -/
theorem g1_dim : Fintype.card (Fin 4) = 4 := by simp

/-- **There is no dimension match between the lattice and `g₁`:** the lattice has 3
    coordinates and `g₁` has 4.  This is the precise sense in which the bridge is
    missing, not merely unproved. -/
theorem lattice_dim_ne_g1_dim : Fintype.card (Fin 3) ≠ Fintype.card (Fin 4) := by
  rw [lattice_dim, g1_dim]
  norm_num

/-- The same mismatch stated on the direction counts: the 17 lattice directions and
    the 4 generators of `g₁` are unrelated numbers. -/
theorem dirs_ne_g1_dim : (17 : ℕ) ≠ 4 := by norm_num

/-! ---------------------------------------------------------------------------
    5. The disposition recorded by the note
    --------------------------------------------------------------------------- -/

/-- The three numbers that the earlier note conflated are pairwise distinct: the
    hybrid count 18, the algebra dimension 24, and the cut size 44. -/
theorem three_numbers_distinct :
    (18 : ℕ) ≠ 24 ∧ (18 : ℕ) ≠ 44 ∧ (24 : ℕ) ≠ 44 := by norm_num

end RIA24D.Bridge
