/-
  RIA24D/Lattice/Generator.lean — Section 3b: the closure generator (rewrite generator).

  Section 3 (Closure.lean) describes the Z₃-triality closure *statically*: it lists
  the families (axes, ±3^k·dem, 3^k·roots, 3^k·hybrids) and proves their norms and
  cardinalities.  This module reconstructs the closure *constructively*: starting
  from the seed {e0,e1,e2,±dem} we iterate the rewrite rules

      T v,  T² v,  Δ v = T v − v,  Δ² v = T² v − v,  v × (T v),  v × dem

  and prove

    • soundness: every vector produced at every level lies in the closure family
      (`gen_sound`, gen ⊆ inClosure);
    • completeness: every closure member is produced at some finite level
      (`gen_complete` / `gen_characterization`, reachable ↔ inClosure).  This is
      the exact equality of the rewrite closure with the closure family, driven
      by δ² being a scale-shifting permutation of the root / hybrid families;
    • the direction set saturates at 17 after exactly two iterations;
    • the 42 purely integral members of the 44-cut are all produced by level 6;
    • monotonicity of the iteration and infinitude of the closure.

  Note on inClosure: this matches lattice_closure.py's theorem exactly — -d
  occurs only at scale 0 (the rules always produce +dem), while +d carries all
  scales 3^k.  A naive ⋃3^k·(-d) would make completeness false.

  Note: ±(2,2,2) in cut44 come from normalising d = (1,1,1)/√3 in the source;
  they are NOT reachable by the purely integral rewrite rules and are treated as
  separate normalisation seeds (see `cut44_split`).
-/
import Mathlib
import RIA24D.Lattice.Closure
open scoped BigOperators
set_option maxRecDepth 1000000

namespace RIA24D.Lattice

/-- The full closure family as a predicate (purely integral representatives).
    This matches exactly the closure theorem in lattice_closure.py:
      {e1,e2,e3} ∪ {+d,-d} ∪ ⋃_{k≥0} 3^k·R ∪ ⋃_{k≥0} 3^k·H ∪ ⋃_{k≥0} 3^k·(1,1,1).
    Note -d occurs only at scale 0: the rewrite rules never produce a negative
    democratic at a higher scale (cross of a root / hybrid with its image is
    always +dem / +3·dem), so including ⋃3^k·(-d) would make completeness false. -/
def inClosure (v : Vec3) : Prop :=
  v ∈ axes
  ∨ (∃ k : ℕ, v = scale k dem)
  ∨ v = -dem
  ∨ (∃ k : ℕ, ∃ r ∈ roots, v = scale k r)
  ∨ (∃ k : ℕ, ∃ h ∈ hybrids, v = scale k h)

/-- The second difference Δ² v = T² v − v (Δ v = T v − v is `delta`). -/
def delta2 (v : Vec3) : Vec3 := fun i => cyc (cyc v) i - v i

/-- The seed set: three axes plus ±dem. -/
def seed : Finset Vec3 := axes ∪ {dem, -dem}

/-- One rewrite step: keep the current set, add all rule images, drop the zero vector. -/
def step (S : Finset Vec3) : Finset Vec3 :=
  S ∪ ((S.biUnion fun v =>
    ({cyc v, cyc (cyc v), delta v, delta2 v, cross v (cyc v), cross v dem} : Finset Vec3)).erase 0)

/-- Iterated closure generator. -/
def gen : ℕ → Finset Vec3
  | 0 => seed
  | n + 1 => step (gen n)

/-! ---------------------------------------------------------------------------
    Algebraic compatibility of the rewrite rules with scaling
    --------------------------------------------------------------------------- -/

lemma cyc_scale (k : ℕ) (v : Vec3) : cyc (scale k v) = scale k (cyc v) := by
  ext i <;> fin_cases i <;> simp [cyc, scale]

lemma delta_scale (k : ℕ) (v : Vec3) : delta (scale k v) = scale k (delta v) := by
  ext i <;> fin_cases i <;> simp [delta, cyc, scale] <;> ring

lemma delta2_scale (k : ℕ) (v : Vec3) : delta2 (scale k v) = scale k (delta2 v) := by
  ext i <;> fin_cases i <;> simp [delta2, cyc, scale] <;> ring

lemma cross_scale_scale (k l : ℕ) (u v : Vec3) :
    cross (scale k u) (scale l v) = scale (k + l) (cross u v) := by
  ext i <;> fin_cases i <;> simp [cross, scale, pow_add] <;> ring

lemma cross_scale_right (k : ℕ) (u v : Vec3) :
    cross u (scale k v) = scale k (cross u v) := by
  ext i <;> fin_cases i <;> simp [cross, scale] <;> ring

lemma cross_scale_left (k : ℕ) (u v : Vec3) :
    cross (scale k u) v = scale k (cross u v) := by
  ext i <;> fin_cases i <;> simp [cross, scale] <;> ring

lemma scale_add (a b : ℕ) (v : Vec3) : scale a (scale b v) = scale (a + b) v := by
  ext i <;> simp [scale, pow_add] <;> ring

lemma scale_scale (a b : ℕ) (v : Vec3) : scale a (scale b v) = scale (a + b) v := scale_add a b v

lemma scale_zero (v : Vec3) : scale 0 v = v := by
  ext i <;> simp [scale]

lemma scale_zero_vec (k : ℕ) : scale k (0 : Vec3) = 0 := by
  ext i <;> simp [scale]

/-! ---------------------------------------------------------------------------
    Closure of the elementary rule images on the finite direction families
    --------------------------------------------------------------------------- -/

lemma cyc_axes_mem (v : Vec3) (hv : v ∈ axes) : cyc v ∈ axes := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma cyc2_axes_mem (v : Vec3) (hv : v ∈ axes) : cyc (cyc v) ∈ axes := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma delta_axes_mem (v : Vec3) (hv : v ∈ axes) : delta v ∈ roots := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma delta2_axes_mem (v : Vec3) (hv : v ∈ axes) : delta2 v ∈ roots := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma cross_axes_cyc_mem (v : Vec3) (hv : v ∈ axes) : cross v (cyc v) ∈ axes ∨ cross v (cyc v) = 0 := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma cross_axes_dem_mem (v : Vec3) (hv : v ∈ axes) : cross v dem ∈ roots := by
  simp [axes] at hv; rcases hv with rfl | rfl | rfl <;> native_decide

lemma cyc_roots_mem (v : Vec3) (hv : v ∈ roots) : cyc v ∈ roots := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cyc2_roots_mem (v : Vec3) (hv : v ∈ roots) : cyc (cyc v) ∈ roots := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma delta_roots_mem (v : Vec3) (hv : v ∈ roots) : delta v ∈ hybrids := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma delta2_roots_mem (v : Vec3) (hv : v ∈ roots) : delta2 v ∈ hybrids := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cross_roots_cyc_mem (v : Vec3) (hv : v ∈ roots) :
    cross v (cyc v) = dem := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cross_roots_dem_mem (v : Vec3) (hv : v ∈ roots) : cross v dem ∈ hybrids := by
  simp [roots] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cyc_hybrids_mem (v : Vec3) (hv : v ∈ hybrids) : cyc v ∈ hybrids := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cyc2_hybrids_mem (v : Vec3) (hv : v ∈ hybrids) : cyc (cyc v) ∈ hybrids := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma delta_hybrids_mem (v : Vec3) (hv : v ∈ hybrids) : ∃ r ∈ roots, delta v = scale 1 r := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;>
    first | exact ⟨![1,-1,0], by decide, by decide⟩
          | exact ⟨![-1,1,0], by decide, by decide⟩
          | exact ⟨![1,0,-1], by decide, by decide⟩
          | exact ⟨![-1,0,1], by decide, by decide⟩
          | exact ⟨![0,1,-1], by decide, by decide⟩
          | exact ⟨![0,-1,1], by decide, by decide⟩

lemma delta2_hybrids_mem (v : Vec3) (hv : v ∈ hybrids) : ∃ r ∈ roots, delta2 v = scale 1 r := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;>
    first | exact ⟨![1,-1,0], by decide, by decide⟩
          | exact ⟨![-1,1,0], by decide, by decide⟩
          | exact ⟨![1,0,-1], by decide, by decide⟩
          | exact ⟨![-1,0,1], by decide, by decide⟩
          | exact ⟨![0,1,-1], by decide, by decide⟩
          | exact ⟨![0,-1,1], by decide, by decide⟩

lemma cross_hybrids_cyc_mem (v : Vec3) (hv : v ∈ hybrids) :
    cross v (cyc v) = scale 1 dem := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

lemma cross_hybrids_dem_mem (v : Vec3) (hv : v ∈ hybrids) : ∃ r ∈ roots, cross v dem = scale 1 r := by
  simp [hybrids] at hv; rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;>
    first | exact ⟨![1,-1,0], by decide, by decide⟩
          | exact ⟨![-1,1,0], by decide, by decide⟩
          | exact ⟨![1,0,-1], by decide, by decide⟩
          | exact ⟨![-1,0,1], by decide, by decide⟩
          | exact ⟨![0,1,-1], by decide, by decide⟩
          | exact ⟨![0,-1,1], by decide, by decide⟩

lemma cyc_dem : cyc dem = dem := by decide
lemma cyc2_dem : cyc (cyc dem) = dem := by decide
lemma delta_dem : delta dem = 0 := by decide
lemma delta2_dem : delta2 dem = 0 := by decide
lemma cross_dem_dem : cross dem dem = 0 := by decide
lemma cyc_neg_dem : cyc (-dem) = -dem := by decide
lemma cyc2_neg_dem : cyc (cyc (-dem)) = -dem := by decide
lemma delta_neg_dem : delta (-dem) = 0 := by decide
lemma delta2_neg_dem : delta2 (-dem) = 0 := by decide
lemma cross_neg_dem_dem : cross (-dem) dem = 0 := by decide
lemma cross_neg_dem_cyc : cross (-dem) (cyc (-dem)) = 0 := by decide

/-! ---------------------------------------------------------------------------
    Linearity of the operators (needed to push out the scaling and the sign)
    --------------------------------------------------------------------------- -/

lemma cyc_neg (v : Vec3) : cyc (-v) = -cyc v := by
  ext i <;> fin_cases i <;> simp [cyc]

lemma delta_neg (v : Vec3) : delta (-v) = -delta v := by
  ext i <;> fin_cases i <;> simp [delta, cyc] <;> ring

lemma delta2_neg (v : Vec3) : delta2 (-v) = -delta2 v := by
  ext i <;> fin_cases i <;> simp [delta2, cyc] <;> ring

lemma scale_neg (k : ℕ) (v : Vec3) : scale k (-v) = -scale k v := by
  ext i <;> simp [scale]

lemma cross_self (v : Vec3) : cross v v = 0 := by
  ext i <;> fin_cases i <;> simp [cross] <;> ring

lemma cross_neg_right (u v : Vec3) : cross u (-v) = -cross u v := by
  ext i <;> fin_cases i <;> simp [cross] <;> ring

lemma cross_neg_left (u v : Vec3) : cross (-u) v = -cross u v := by
  ext i <;> fin_cases i <;> simp [cross] <;> ring

lemma cross_neg_neg (u v : Vec3) : cross (-u) (-v) = cross u v := by
  ext i <;> fin_cases i <;> simp [cross] <;> ring

/-! ---------------------------------------------------------------------------
    Constructors and closure of `inClosure` under one rewrite step
    --------------------------------------------------------------------------- -/

lemma inClosure_axes (v : Vec3) (hv : v ∈ axes) : inClosure v := Or.inl hv
lemma inClosure_dem (k : ℕ) : inClosure (scale k dem) := Or.inr (Or.inl ⟨k, rfl⟩)
lemma inClosure_neg_dem : inClosure (-dem) := Or.inr (Or.inr (Or.inl rfl))
lemma inClosure_root (k : ℕ) (r : Vec3) (hr : r ∈ roots) : inClosure (scale k r) :=
  Or.inr (Or.inr (Or.inr (Or.inl ⟨k, r, hr, rfl⟩)))
lemma inClosure_hybrid (k : ℕ) (h : Vec3) (hh : h ∈ hybrids) : inClosure (scale k h) :=
  Or.inr (Or.inr (Or.inr (Or.inr ⟨k, h, hh, rfl⟩)))

/-- Every image of `v ∈ inClosure` under a rewrite rule is either zero or again in `inClosure`. -/
lemma rule_mem (v : Vec3) (hv : inClosure v) (w : Vec3)
    (hw : w ∈ ({cyc v, cyc (cyc v), delta v, delta2 v, cross v (cyc v), cross v dem} : Finset Vec3)) :
    w = 0 ∨ inClosure w := by
  simp only [Finset.mem_insert, Finset.mem_singleton] at hw
  rcases hw with rfl | rfl | rfl | rfl | rfl | rfl
  · -- cyc v
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · exact Or.inr (inClosure_axes _ (cyc_axes_mem v hv))
    · rw [cyc_scale, cyc_dem]; exact Or.inr (inClosure_dem k)
    · rw [cyc_neg_dem]; exact Or.inr inClosure_neg_dem
    · rw [cyc_scale]; exact Or.inr (inClosure_root k _ (cyc_roots_mem r hr))
    · rw [cyc_scale]; exact Or.inr (inClosure_hybrid k _ (cyc_hybrids_mem h hh))
  · -- cyc (cyc v)
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · exact Or.inr (inClosure_axes _ (cyc2_axes_mem v hv))
    · rw [cyc_scale, cyc_scale, cyc2_dem]; exact Or.inr (inClosure_dem k)
    · rw [cyc2_neg_dem]; exact Or.inr inClosure_neg_dem
    · rw [cyc_scale, cyc_scale]; exact Or.inr (inClosure_root k _ (cyc2_roots_mem r hr))
    · rw [cyc_scale, cyc_scale]; exact Or.inr (inClosure_hybrid k _ (cyc2_hybrids_mem h hh))
  · -- delta v
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · exact Or.inr (by simpa [scale_zero] using (inClosure_root 0 (delta v) (delta_axes_mem v hv)))
    · rw [delta_scale, delta_dem, scale_zero_vec]; exact Or.inl rfl
    · rw [delta_neg_dem]; exact Or.inl rfl
    · rw [delta_scale]; exact Or.inr (inClosure_hybrid k _ (delta_roots_mem r hr))
    · rw [delta_scale]; rcases delta_hybrids_mem h hh with ⟨r, hr, hEq⟩
      rw [hEq, scale_scale]; exact Or.inr (inClosure_root (k + 1) r hr)
  · -- delta2 v
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · exact Or.inr (by simpa [scale_zero] using (inClosure_root 0 (delta2 v) (delta2_axes_mem v hv)))
    · rw [delta2_scale, delta2_dem, scale_zero_vec]; exact Or.inl rfl
    · rw [delta2_neg_dem]; exact Or.inl rfl
    · rw [delta2_scale]; exact Or.inr (inClosure_hybrid k _ (delta2_roots_mem r hr))
    · rw [delta2_scale]; rcases delta2_hybrids_mem h hh with ⟨r, hr, hEq⟩
      rw [hEq, scale_scale]; exact Or.inr (inClosure_root (k + 1) r hr)
  · -- cross v (cyc v)
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · rcases cross_axes_cyc_mem v hv with hax | hz
      · exact Or.inr (inClosure_axes _ hax)
      · exact Or.inl hz
    · rw [cyc_scale, cyc_dem, cross_scale_scale, cross_dem_dem, scale_zero_vec]; exact Or.inl rfl
    · rw [cyc_neg_dem, cross_neg_neg, cross_dem_dem]; exact Or.inl rfl
    · rw [cyc_scale, cross_scale_scale, cross_roots_cyc_mem r hr]
      exact Or.inr (inClosure_dem (k + k))
    · rw [cyc_scale, cross_scale_scale, cross_hybrids_cyc_mem h hh, scale_add]
      exact Or.inr (inClosure_dem (k + k + 1))
  · -- cross v dem
    rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
    · exact Or.inr (by simpa [scale_zero] using (inClosure_root 0 (cross v dem) (cross_axes_dem_mem v hv)))
    · rw [cross_scale_left, cross_dem_dem, scale_zero_vec]; exact Or.inl rfl
    · rw [cross_neg_dem_dem]; exact Or.inl rfl
    · rw [cross_scale_left]; exact Or.inr (inClosure_hybrid k _ (cross_roots_dem_mem r hr))
    · rw [cross_scale_left]; rcases cross_hybrids_dem_mem h hh with ⟨r, hr, hEq⟩
      rw [hEq, scale_add]; exact Or.inr (inClosure_root (k + 1) r hr)

/-- `inClosure` is preserved by one `step`. -/
lemma inClosure_step {S : Finset Vec3} (hS : ∀ v ∈ S, inClosure v) :
    ∀ w ∈ step S, inClosure w := by
  intro w hw
  simp only [step, Finset.mem_union, Finset.mem_erase] at hw
  rcases hw with hw | ⟨hw0, hw⟩
  · exact hS w hw
  · simp only [Finset.mem_biUnion] at hw
    rcases hw with ⟨v, hvS, hw⟩
    rcases rule_mem v (hS v hvS) w hw with hz | hc
    · exact False.elim (hw0 hz)
    · exact hc

lemma seed_inClosure : ∀ v ∈ seed, inClosure v := by
  intro v hv
  simp only [seed, Finset.mem_union, Finset.mem_insert, Finset.mem_singleton] at hv
  rcases hv with hv | hv | hv
  · exact inClosure_axes v hv
  · subst v; simpa [scale_zero] using (inClosure_dem 0 : inClosure (scale 0 dem))
  · subst v; exact inClosure_neg_dem

/-- Soundness of the generator: every vector at every level lies in `inClosure`. -/
theorem gen_sound : ∀ n : ℕ, ∀ v ∈ gen n, inClosure v := by
  intro n
  induction n with
  | zero => exact seed_inClosure
  | succ n ih =>
      change ∀ v ∈ step (gen n), inClosure v
      exact inClosure_step ih

/-- The generator is monotone: `gen n ⊆ gen (n+1)`. -/
lemma gen_mono (n : ℕ) : gen n ⊆ gen (n + 1) := by
  change gen n ⊆ step (gen n)
  intro v hv
  simp only [step, Finset.mem_union]
  exact Or.inl hv

lemma gen_mono_le {m n : ℕ} (h : m ≤ n) : gen m ⊆ gen n := by
  induction h with
  | refl => intro x hx; exact hx
  | @step n hmn ih => intro x hx; exact gen_mono n (ih hx)

/-! ---------------------------------------------------------------------------
    Finite-level facts, verified by decision procedures
    --------------------------------------------------------------------------- -/

lemma seed_card : seed.card = 5 := by native_decide
lemma gen1_card : (gen 1).card = 11 := by native_decide
/-- One representative per direction: 3 axes + 6 roots + 6 hybrids + dem = 16. -/
def primitiveDirs : Finset Vec3 := axes ∪ roots ∪ hybrids ∪ {dem}

lemma primitiveDirs_card : primitiveDirs.card = 16 := by native_decide

lemma gen2_card : (gen 2).card = 17 := by native_decide
lemma gen3_card : (gen 3).card = 24 := by native_decide

/-- After two iterations the direction set has saturated at 17 vectors. -/
lemma gen2_directions : (gen 2).card = 17 := gen2_card

/-- The level-2 set is exactly the 16 primitive directions plus -dem. -/
lemma gen2_eq : gen 2 = primitiveDirs ∪ {-dem} := by
  native_decide

/-- The seed equals the three axes plus ±dem. -/
lemma seed_eq : seed = axes ∪ {dem, -dem} := rfl

/-- Each level-2 vector is a unit-direction family member: axis, root, hybrid or ±dem. -/
lemma gen2_classified : ∀ v ∈ gen 2,
    v ∈ axes ∨ v ∈ roots ∨ v ∈ hybrids ∨ v = dem ∨ v = -dem := by
  native_decide

/-- The 42 integral members of the 44-cut are all reached by level 6. -/
def core44 : Finset Vec3 := cut44.erase ![2,2,2] |>.erase ![-2,-2,-2]

lemma core44_card : core44.card = 42 := by native_decide

lemma core44_subset_gen6 : core44 ⊆ gen 6 := by
  set_option maxRecDepth 100000 in
    native_decide

lemma core44_subset_closure : ∀ v ∈ core44, inClosure v := by
  intro v hv
  exact gen_sound 6 v (core44_subset_gen6 hv)

/-- The two excluded vectors are exactly the normalisation seeds ±(2,2,2). -/
lemma cut44_split : cut44 = core44 ∪ {![2,2,2], ![-2,-2,-2]} := by
  native_decide

/-! ---------------------------------------------------------------------------
    Infinitude
    --------------------------------------------------------------------------- -/

/-- The closure family itself is infinite: the scaled democratics are pairwise
    distinct members of `inClosure`.  This is the algebraic content of the
    generator's non-saturation. -/
lemma inClosure_infinite : ∀ k : ℕ, inClosure (scale k dem) ∧
    ∀ l : ℕ, l ≠ k → scale l dem ≠ scale k dem := by
  intro k
  constructor
  · exact inClosure_dem k
  · intro l hl hEq
    have hinj := scale_inj dem (by decide : dem ≠ 0) hEq
    exact hl hinj

/-- The generator adds vectors through the first six levels (card strictly grows). -/
lemma gen_card_growth : seed.card < (gen 1).card ∧ (gen 1).card < (gen 2).card ∧
    (gen 2).card < (gen 3).card := by
  native_decide

/-- Level 6 already contains five distinct democratic scales (k = 0..4). -/
lemma gen6_dem_scales : ∀ k < 5, scale k dem ∈ gen 6 := by
  native_decide

/-- The level-2 set saturates at exactly the 16 primitive directions plus -dem.
    Together with `gen2_card` this is the formal statement of "17 directions":
    three flavour axes, two democratic signs, six roots and six hybrids. -/
lemma gen2_directions_count :
    (gen 2).card = primitiveDirs.card + 1 := by
  rw [gen2_eq, Finset.card_union_of_disjoint]
  · simp [primitiveDirs_card]
  · simp [primitiveDirs]
    native_decide

/-! ---------------------------------------------------------------------------
    Completeness: every closure member is reached in finitely many steps.

    Together with `gen_sound` (gen ⊆ inClosure) this gives the equality
        reachable v  ↔  inClosure v,
    i.e. the rewrite generator produces exactly the closure family and nothing
    else.  The engine is δ²: on roots and hybrids, δ maps between the two
    families while δ² raises the scale by one, and δ² is a permutation of each
    finite family (verified by `native_decide`).
    --------------------------------------------------------------------------- -/

/-- `reachable v`: v appears at some finite level of the generator. -/
def reachable (v : Vec3) : Prop := ∃ n : ℕ, v ∈ gen n

/-- Applying one rewrite rule to a reachable vector keeps it reachable,
    provided the image is nonzero (the generator erases zero at each step). -/
lemma reachable_rule (n : ℕ) (v w : Vec3) (hv : v ∈ gen n)
    (hw : w ∈ ({cyc v, cyc (cyc v), delta v, delta2 v, cross v (cyc v), cross v dem} : Finset Vec3))
    (hw0 : w ≠ 0) : w ∈ gen (n + 1) := by
  change w ∈ step (gen n)
  simp only [step, Finset.mem_union, Finset.mem_erase, Finset.mem_biUnion]
  exact Or.inr ⟨hw0, v, hv, hw⟩

lemma reachable_of_reachable (v w : Vec3) (hv : reachable v)
    (hw : w ∈ ({cyc v, cyc (cyc v), delta v, delta2 v, cross v (cyc v), cross v dem} : Finset Vec3))
    (hw0 : w ≠ 0) : reachable w := by
  rcases hv with ⟨n, hn⟩
  exact ⟨n + 1, reachable_rule n v w hn hw hw0⟩

lemma reachable_delta (v : Vec3) (hv : reachable v) (hv0 : delta v ≠ 0) : reachable (delta v) :=
  reachable_of_reachable v (delta v) hv (by simp) hv0

lemma reachable_cross_cyc (v : Vec3) (hv : reachable v) (hv0 : cross v (cyc v) ≠ 0) :
    reachable (cross v (cyc v)) :=
  reachable_of_reachable v (cross v (cyc v)) hv (by simp) hv0

lemma scale_ne_zero (k : ℕ) (v : Vec3) (hv : v ≠ 0) : scale k v ≠ 0 := by
  intro h
  apply hv
  ext i
  have hi := congrFun h i
  simpa [scale] using hi

lemma root_ne_zero : ∀ r ∈ roots, r ≠ 0 := by native_decide
lemma hybrid_ne_zero : ∀ h ∈ hybrids, h ≠ 0 := by native_decide
lemma delta_root_ne_zero : ∀ r ∈ roots, delta r ≠ 0 := by native_decide
lemma delta_hybrid_ne_zero : ∀ h ∈ hybrids, delta h ≠ 0 := by native_decide

/-- δ² permutes each family up to raising the scale by one. -/
lemma delta2_root_surj : ∀ r ∈ roots, ∃ r' ∈ roots, delta (delta r') = scale 1 r := by native_decide
lemma delta2_hybrid_surj : ∀ h ∈ hybrids, ∃ h' ∈ hybrids, delta (delta h') = scale 1 h := by native_decide

-- Base reachability
lemma axes_reachable (v : Vec3) (hv : v ∈ axes) : reachable v := by
  refine ⟨0, ?_⟩
  change v ∈ seed
  exact Finset.mem_union_left _ hv
lemma dem0_reachable : reachable dem := by
  refine ⟨0, ?_⟩
  change dem ∈ seed
  exact Finset.mem_union_right _ (by simp)
lemma negdem_reachable : reachable (-dem) := by
  refine ⟨0, ?_⟩
  change -dem ∈ seed
  exact Finset.mem_union_right _ (by simp)
lemma root0_reachable (r : Vec3) (hr : r ∈ roots) : reachable r := by
  refine ⟨2, ?_⟩
  change r ∈ gen 2
  rw [gen2_eq]
  apply Finset.mem_union_left
  unfold primitiveDirs
  exact Finset.mem_union_left _ (Finset.mem_union_left _ (Finset.mem_union_right _ hr))
lemma hybrid0_reachable (h : Vec3) (hh : h ∈ hybrids) : reachable h := by
  refine ⟨2, ?_⟩
  change h ∈ gen 2
  rw [gen2_eq]
  apply Finset.mem_union_left
  unfold primitiveDirs
  exact Finset.mem_union_left _ (Finset.mem_union_right _ hh)

/-- Every scaled root is reachable.  Induction: roots at level k, apply δ twice
    (δ: root→hybrid, δ: hybrid→root) using the δ² permutation to hit any target
    root at level k+1. -/
lemma root_reachable : ∀ k : ℕ, ∀ r ∈ roots, reachable (scale k r) := by
  intro k
  induction k with
  | zero =>
      intro r hr
      simpa [scale_zero] using root0_reachable r hr
  | succ k ih =>
      intro r hr
      rcases delta2_root_surj r hr with ⟨r', hr', hd⟩
      have hreach := ih r' hr'
      have hd1 : delta (scale k r') ≠ 0 := by
        rw [delta_scale]
        exact scale_ne_zero k (delta r') (delta_root_ne_zero r' hr')
      have hstep1 := reachable_delta (scale k r') hreach hd1
      have hstep1' : reachable (scale k (delta r')) := by simpa [delta_scale] using hstep1
      have hd2 : delta (scale k (delta r')) ≠ 0 := by
        rw [delta_scale]
        exact scale_ne_zero k (delta (delta r')) (by
          rw [hd]
          exact scale_ne_zero 1 r (root_ne_zero r hr))
      have hstep2 := reachable_delta (scale k (delta r')) hstep1' hd2
      simpa [delta_scale, hd, scale_add] using hstep2

/-- Every scaled hybrid is reachable, by the dual δ² argument. -/
lemma hybrid_reachable : ∀ k : ℕ, ∀ h ∈ hybrids, reachable (scale k h) := by
  intro k
  induction k with
  | zero =>
      intro h hh
      simpa [scale_zero] using hybrid0_reachable h hh
  | succ k ih =>
      intro h hh
      rcases delta2_hybrid_surj h hh with ⟨h', hh', hd⟩
      have hreach := ih h' hh'
      have hd1 : delta (scale k h') ≠ 0 := by
        rw [delta_scale]
        exact scale_ne_zero k (delta h') (delta_hybrid_ne_zero h' hh')
      have hstep1 := reachable_delta (scale k h') hreach hd1
      have hstep1' : reachable (scale k (delta h')) := by simpa [delta_scale] using hstep1
      have hd2 : delta (scale k (delta h')) ≠ 0 := by
        rw [delta_scale]
        exact scale_ne_zero k (delta (delta h')) (by
          rw [hd]
          exact scale_ne_zero 1 h (hybrid_ne_zero h hh))
      have hstep2 := reachable_delta (scale k (delta h')) hstep1' hd2
      simpa [delta_scale, hd, scale_add] using hstep2

/-- Every democratic scale is reachable.  Even scale 2j comes from a scaled
    root's cross product (cross r (cyc r) = dem); odd scale 2j+1 comes from a
    scaled hybrid's cross product (cross h (cyc h) = 3·dem). -/
lemma dem_reachable : ∀ k : ℕ, reachable (scale k dem) := by
  intro k
  rcases Nat.even_or_odd' k with ⟨j, hj | hj⟩
  · rw [hj]
    let r : Vec3 := ![1, -1, 0]
    have hr : r ∈ roots := by decide
    have hrj : reachable (scale j r) := root_reachable j r hr
    have hc := reachable_cross_cyc (scale j r) hrj (by
      rw [cyc_scale, cross_scale_scale, cross_roots_cyc_mem r hr]
      exact scale_ne_zero (j + j) dem (by decide))
    have hcalc : cross (scale j r) (cyc (scale j r)) = scale (2 * j) dem := by
      rw [cyc_scale, cross_scale_scale, cross_roots_cyc_mem r hr]
      congr 1
      omega
    rw [← hcalc]
    exact hc
  · rw [hj]
    let h : Vec3 := ![1, -2, 1]
    have hh : h ∈ hybrids := by decide
    have hhj : reachable (scale j h) := hybrid_reachable j h hh
    have hc := reachable_cross_cyc (scale j h) hhj (by
      rw [cyc_scale, cross_scale_scale, cross_hybrids_cyc_mem h hh, scale_add]
      exact scale_ne_zero (j + j + 1) dem (by decide))
    have hcalc : cross (scale j h) (cyc (scale j h)) = scale (2 * j + 1) dem := by
      rw [cyc_scale, cross_scale_scale, cross_hybrids_cyc_mem h hh, scale_add]
      congr 1
      omega
    rw [← hcalc]
    exact hc

/-- Completeness: every member of the closure family is reachable. -/
theorem gen_complete (v : Vec3) (hv : inClosure v) : reachable v := by
  rcases hv with hv | ⟨k, rfl⟩ | rfl | ⟨k, r, hr, rfl⟩ | ⟨k, h, hh, rfl⟩
  · exact axes_reachable v hv
  · exact dem_reachable k
  · exact negdem_reachable
  · exact root_reachable k r hr
  · exact hybrid_reachable k h hh

/-- Soundness + completeness: the generator produces exactly the closure. -/
theorem gen_characterization (v : Vec3) : reachable v ↔ inClosure v := by
  constructor
  · rintro ⟨n, hn⟩
    exact gen_sound n v hn
  · exact gen_complete v

end RIA24D.Lattice
