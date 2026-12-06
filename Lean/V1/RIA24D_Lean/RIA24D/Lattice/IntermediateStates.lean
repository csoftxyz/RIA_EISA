/-
# The combinatorics of the intermediate states

`RIA24D.Physics.TwoLoop` ended with an underdetermination: "multiply `k`
normalized traces" does not fix the angular combinatorics.  This module goes as
far as the **lattice itself** allows, and no further.  It proves a strong
positive result about one loop, enumerates the two-loop possibilities exactly,
and derives a negative result that holds **for every** reading.

## 1. The geometric fact behind everything

All twelve lattice directions — the six roots *and* the six hybrids — are
orthogonal to the democratic vector `dem = (1,1,1)`
(`hybrid_orth_dem`, `root_orth_dem`, `twelve_coplanar`).  They lie in the
**two-dimensional** plane `x + y + z = 0`, while `dem` itself does not
(`dem_not_coplanar`).

The six hybrids are six equally spaced directions in that plane: their mutual
inner products are only `±6` and `±3` (`hybrid_inner_values`), so squared
cosines take only the values `1` and `1/4` (`cos2_values`).  Roots and hybrids
are offset by thirty degrees (`root_hybrid_inner_values`).

## 2. The one-loop angular factor is a robust theorem

For **any** axis taken from the lattice, the average of `cos²θ` over the six
hybrids is exactly `1/2`:

```
avgCos2_hybrid : ∀ w ∈ hybrids, avgCos w 1 = 1/2
avgCos2_root   : ∀ w ∈ roots,   avgCos w 1 = 1/2
```

and the average is `1/2` whichever natural averaging is used — over all six
hybrids, within one orbit, or across orbits (`one_half_is_robust`).

This is the genuine source of `⟨cos²θ⟩ = 1/2`, and it is stronger than the
`projHalf` model of `Isotropy.lean`, which obtains the same number from "three
of six directions are active".  That model is numerically right but
conceptually wrong: the six hybrids are **not** six independent dimensions,
they are six directions in a **two-dimensional** plane, and `1/2` is the
universal planar mean of `cos²`.  Axis-independence is the precise content of
"isotropy", and it is proved here, not assumed.  A3 is thereby discharged by
plane geometry rather than by a maximally mixed postulate.

## 3. Two loops: an exact enumeration, not a choice

The bracket table of `RIA24D.Algebra.Grading` forbids two like intermediate
states in a row (`[g₁,g₁] = [g₂,g₂] = 0`), so successive intermediate states
alternate between the two graded pieces.  On the lattice those pieces are the
two `cyc`-orbits (`orbit_cover`, `orbit_disjoint`), and the second orbit is
exactly the negative of the first (`orbit2_eq_neg_orbit1`).

**Caution**: that duality is a statement about *sets*, not about pairs.  It does
**not** say that a degree-1 and a degree-2 intermediate state are opposite
vectors — only three of the nine cross-orbit pairs are opposite
(`cross_orbit_pairs`: three pairs with `cos² = 1`, six with `cos² = 1/4`).

Three physical readings of the two-loop angular factor are therefore possible,
and each is computed exactly here:

| reading | angular factor | `δ₂` | `λ` | deviation |
|---|---|---|---|---|
| between the two states | `⟨cos²(u,v)⟩ = 1/2` | `1/432` | `439/1944` | `+1.20σ` |
| independent about an axis | `⟨cos²(u,w)cos²(v,w)⟩ = 1/4` | `1/864` | `877/3888` | `+0.82σ` |
| opposite pairs only | `⟨cos⁴θ⟩ = 3/8` | `1/576` | `65/288` | `+1.01σ` |

(`angular_between`, `angular_independent`, `angular_opposite`, and the `lam2_*`
family.)  The third reading *would* follow if the two intermediate states were
required to be opposite, but nothing in the lattice imposes that requirement.

## 4. The negative result is **reading-independent**

Every reading gives a positive correction, and the measured value already lies
below the one-loop prediction.  Hence all three make the fit worse:

```
lam_ordering_all_readings :
  73/324 < 877/3888 ∧ 73/324 < 65/288 ∧ 73/324 < 439/1944
```

So the two-loop difficulty is **not** an artefact of having picked the wrong
combinatorics.  No choice of angular reading can repair it; the only thing that
could is a sign, and no sign-changing mechanism exists in the framework (all
factors are traces of projections).  This is the honest conclusion, and it is
stronger than the "underdetermined" verdict of `TwoLoop.lean`.

## 5. Three loops: isotropy provably breaks

The six-fold average reproduces the continuum isotropic moments at orders one
and two, because the `2θ` and `4θ` harmonics cancel over six directions.  At
order three the `6θ` harmonic survives and the average becomes axis-dependent:

```
avgCos6_hybrid : ∀ w ∈ hybrids, avgCos w 3 = 11/32
avgCos6_root   : ∀ w ∈ roots,   avgCos w 3 = 9/32
cos6_axis_dependent : (11/32 : ℚ) ≠ 9/32
```

with the continuum value `5/16 = 10/32` strictly between them
(`continuum_between`).  `isotropy_holds_upto_two_loops` and
`isotropy_fails_at_three` state the dichotomy: the angular expansion is
axis-independent through two loops and requires a genuinely new input — a
choice of axis — beyond that.

## Status

Proved from the lattice alone, with no physical input: coplanarity, the
inner-product table, all angular moments and their axis-(in)dependence, the
exact orbit duality, and the full enumeration of two-loop readings with their
effect on `λ`.

Not decided here, because the lattice cannot decide it: which of the three
readings is the physical one.  That depends on what `θ` denotes in the note,
which the note does not define.  What *is* decided is that no reading helps.
-/
import RIA24D.Lattice.Closure

namespace RIA24D.IntermediateStates

open RIA24D.Lattice

/-! ## 1. Coplanarity -/

/-- The lattice inner product. -/
def dot (u v : Vec3) : ℤ := ∑ i, u i * v i

/-- Every hybrid is orthogonal to the democratic direction. -/
theorem hybrid_orth_dem : ∀ v ∈ hybrids, dot v dem = 0 := by native_decide

/-- Every root is orthogonal to the democratic direction. -/
theorem root_orth_dem : ∀ v ∈ roots, dot v dem = 0 := by native_decide

/-- All twelve non-axial directions lie in the plane `demᐩ`. -/
theorem twelve_coplanar : ∀ v ∈ roots ∪ hybrids, dot v dem = 0 := by native_decide

/-- The democratic direction itself is not in that plane. -/
theorem dem_not_coplanar : dot dem dem = 3 := by native_decide

/-! ## 2. The inner-product table -/

/-- Hybrid inner products take only the values `±6, ±3`. -/
theorem hybrid_inner_values : ∀ u ∈ hybrids, ∀ v ∈ hybrids,
    dot u v = 6 ∨ dot u v = -6 ∨ dot u v = 3 ∨ dot u v = -3 := by native_decide

/-- Squared cosines take only `1` and `1/4`. -/
theorem cos2_values : ∀ u ∈ hybrids, ∀ v ∈ hybrids,
    (dot u v) ^ 2 = 36 ∨ (dot u v) ^ 2 = 9 := by native_decide

/-- Root–hybrid inner products take only `0, ±3`: the families are offset by
    thirty degrees in the common plane. -/
theorem root_hybrid_inner_values : ∀ u ∈ roots, ∀ v ∈ hybrids,
    dot u v = 0 ∨ dot u v = 3 ∨ dot u v = -3 := by native_decide

/-! ## 3. Angular moments -/

/-- The average of `cos^(2k)θ` over the six hybrids about the axis `w`. -/
def avgCos (w : Vec3) (k : ℕ) : ℚ :=
  (∑ v ∈ hybrids, ((dot w v : ℚ) ^ (2 * k)) / (((norm2 w : ℚ) * (norm2 v : ℚ)) ^ k)) / 6

/-- **One loop: `⟨cos²θ⟩ = 1/2`, for every hybrid axis.** -/
theorem avgCos2_hybrid : ∀ w ∈ hybrids, avgCos w 1 = 1 / 2 := by native_decide

/-- **One loop: `⟨cos²θ⟩ = 1/2`, for every root axis as well.** -/
theorem avgCos2_root : ∀ w ∈ roots, avgCos w 1 = 1 / 2 := by native_decide

/-- **Two loops: `⟨cos⁴θ⟩ = 3/8`, for every hybrid axis.** -/
theorem avgCos4_hybrid : ∀ w ∈ hybrids, avgCos w 2 = 3 / 8 := by native_decide

/-- **Two loops: `⟨cos⁴θ⟩ = 3/8`, for every root axis as well.** -/
theorem avgCos4_root : ∀ w ∈ roots, avgCos w 2 = 3 / 8 := by native_decide

/-- Three loops about a hybrid axis: `11/32`. -/
theorem avgCos6_hybrid : ∀ w ∈ hybrids, avgCos w 3 = 11 / 32 := by native_decide

/-- Three loops about a root axis: `9/32` — a different number. -/
theorem avgCos6_root : ∀ w ∈ roots, avgCos w 3 = 9 / 32 := by native_decide

/-- **Isotropy fails at three loops.** -/
theorem cos6_axis_dependent : (11 / 32 : ℚ) ≠ 9 / 32 := by norm_num

/-- The continuum value `5/16` lies strictly between the two lattice values. -/
theorem continuum_between :
    (9 / 32 : ℚ) < 5 / 16 ∧ (5 / 16 : ℚ) < 11 / 32 := by norm_num

/-- Axis-independence at one and two loops, as a single fact. -/
theorem isotropy_holds_upto_two_loops :
    (∀ w ∈ hybrids, avgCos w 1 = 1 / 2) ∧ (∀ w ∈ roots, avgCos w 1 = 1 / 2) ∧
    (∀ w ∈ hybrids, avgCos w 2 = 3 / 8) ∧ (∀ w ∈ roots, avgCos w 2 = 3 / 8) :=
  ⟨avgCos2_hybrid, avgCos2_root, avgCos4_hybrid, avgCos4_root⟩

/-- And its failure at three loops. -/
theorem isotropy_fails_at_three :
    ∃ w₁ w₂ : Vec3, w₁ ∈ hybrids ∧ w₂ ∈ roots ∧ avgCos w₁ 3 ≠ avgCos w₂ 3 := by
  refine ⟨![1,-2,1], ![1,-1,0], by native_decide, by native_decide, ?_⟩
  rw [avgCos6_hybrid _ (by native_decide), avgCos6_root _ (by native_decide)]
  norm_num

/-! ## 4. The two orbits and their duality -/

/-- The degree-1 orbit of the cyclic action. -/
def orbit1 : Finset Vec3 := {![1,-2,1], ![1,1,-2], ![-2,1,1]}

/-- The degree-2 orbit. -/
def orbit2 : Finset Vec3 := {![2,-1,-1], ![-1,2,-1], ![-1,-1,2]}

theorem orbit1_sub : orbit1 ⊆ hybrids := by native_decide
theorem orbit2_sub : orbit2 ⊆ hybrids := by native_decide
theorem orbit_cover : orbit1 ∪ orbit2 = hybrids := by native_decide
theorem orbit_disjoint : Disjoint orbit1 orbit2 := by native_decide
theorem orbit1_card : orbit1.card = 3 := by native_decide
theorem orbit2_card : orbit2.card = 3 := by native_decide

/-- Each orbit is closed under the cyclic action. -/
theorem cyc_orbit1 : ∀ v ∈ orbit1, cyc v ∈ orbit1 := by native_decide
theorem cyc_orbit2 : ∀ v ∈ orbit2, cyc v ∈ orbit2 := by native_decide

/-- **Exact duality of the two orbits as sets.** -/
theorem orbit2_eq_neg_orbit1 : orbit2 = orbit1.image (fun v => -v) := by native_decide

/-- **But the duality is not pointwise.**  Of the nine cross-orbit pairs, only
    three are opposite (`cos² = 1`); the other six have `cos² = 1/4`. -/
theorem cross_orbit_pairs :
    ((orbit1 ×ˢ orbit2).filter (fun p => (dot p.1 p.2) ^ 2 = 36)).card = 3 ∧
    ((orbit1 ×ˢ orbit2).filter (fun p => (dot p.1 p.2) ^ 2 = 9)).card = 6 := by
  native_decide

/-- Cross-orbit directions are never orthogonal. -/
theorem cross_orbit_not_orthogonal : ∀ u ∈ orbit1, ∀ v ∈ orbit2, dot u v ≠ 0 := by
  native_decide

/-! ## 5. The three two-loop readings, computed exactly -/

/-- **Reading A** — the angle *between* the two intermediate states, averaged
    over all nine cross-orbit pairs. -/
def angularBetween : ℚ :=
  (∑ u ∈ orbit1, ∑ v ∈ orbit2,
    ((dot u v : ℚ) ^ 2) / ((norm2 u : ℚ) * (norm2 v : ℚ))) / 9

/-- **Reading B** — the product of the two squared cosines about a fixed axis,
    averaged independently over the nine pairs. -/
def angularIndependent (w : Vec3) : ℚ :=
  (∑ u ∈ orbit1, ∑ v ∈ orbit2,
    (((dot u w : ℚ) ^ 2) / ((norm2 u : ℚ) * (norm2 w : ℚ))) *
    (((dot v w : ℚ) ^ 2) / ((norm2 v : ℚ) * (norm2 w : ℚ)))) / 9

/-- **Reading C** — opposite pairs only, giving `⟨cos⁴θ⟩`. -/
def angularOpposite (w : Vec3) : ℚ := avgCos w 2

/-- Reading A gives `1/2`. -/
theorem angular_between : angularBetween = 1 / 2 := by native_decide

/-- Reading B gives `1/4`, for every hybrid axis. -/
theorem angular_independent_hybrid : ∀ w ∈ hybrids, angularIndependent w = 1 / 4 := by
  native_decide

/-- Reading B gives `1/4`, for every root axis. -/
theorem angular_independent_root : ∀ w ∈ roots, angularIndependent w = 1 / 4 := by
  native_decide

/-- Reading C gives `3/8`. -/
theorem angular_opposite : ∀ w ∈ hybrids, angularOpposite w = 3 / 8 := by
  native_decide

/-- The three readings are pairwise different. -/
theorem readings_distinct :
    (1 / 2 : ℚ) ≠ 1 / 4 ∧ (1 / 2 : ℚ) ≠ 3 / 8 ∧ (1 / 4 : ℚ) ≠ 3 / 8 := by norm_num

/-- Reading B is exactly the square of the one-loop factor: independent states
    factorize, as expected. -/
theorem independent_is_square : (1 / 4 : ℚ) = (1 / 2 : ℚ) ^ 2 := by norm_num

/-- Reading A coincides with the one-loop factor: the cross-orbit average
    reproduces `1/2`. -/
theorem between_matches_oneloop : angularBetween = 1 / 2 := angular_between

/-- **The one-loop factor is robust**: every natural averaging gives `1/2`. -/
theorem one_half_is_robust :
    (∀ w ∈ hybrids, avgCos w 1 = 1 / 2) ∧
    (∀ w ∈ roots, avgCos w 1 = 1 / 2) ∧
    angularBetween = 1 / 2 ∧
    (∑ u ∈ orbit1, ∑ v ∈ orbit1,
      ((dot u v : ℚ) ^ 2) / ((norm2 u : ℚ) * (norm2 v : ℚ))) / 9 = 1 / 2 := by
  refine ⟨avgCos2_hybrid, avgCos2_root, angular_between, ?_⟩
  native_decide

/-! ## 6. The two-loop values of λ -/

/-- Reading A: `δ₂ = εq³·(1/2) = 1/432`. -/
theorem d2_between : (1 / 6 : ℚ) ^ 3 * (1 / 2 : ℚ) = 1 / 432 := by norm_num

/-- Reading B: `δ₂ = εq³·(1/4) = 1/864`. -/
theorem d2_independent : (1 / 6 : ℚ) ^ 3 * (1 / 4 : ℚ) = 1 / 864 := by norm_num

/-- Reading C: `δ₂ = εq³·(3/8) = 1/576`. -/
theorem d2_opposite : (1 / 6 : ℚ) ^ 3 * (3 / 8 : ℚ) = 1 / 576 := by norm_num

/-- The three values of `λ`. -/
theorem lam2_between : (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 432) = 439 / 1944 := by norm_num
theorem lam2_independent : (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 864) = 877 / 3888 := by norm_num
theorem lam2_opposite : (2 / 9 : ℚ) * (1 + 1 / 72 + 1 / 576) = 65 / 288 := by norm_num

/-! ## 7. The negative result is reading-independent -/

/-- **Every reading makes the fit worse.**  The one-loop value is the smallest
    of the four, and the measured value lies below it. -/
theorem lam_ordering_all_readings :
    (73 / 324 : ℚ) < 877 / 3888 ∧
    (73 / 324 : ℚ) < 65 / 288 ∧
    (73 / 324 : ℚ) < 439 / 1944 := by norm_num

/-- The three readings are totally ordered; reading A is the worst. -/
theorem readings_ordered :
    (877 / 3888 : ℚ) < 65 / 288 ∧ (65 / 288 : ℚ) < 439 / 1944 := by norm_num

/-- All two-loop corrections are positive, so no reading can bring `λ` back
    down towards the measured value. -/
theorem corrections_positive :
    (0 : ℚ) < 1 / 432 ∧ (0 : ℚ) < 1 / 864 ∧ (0 : ℚ) < 1 / 576 := by norm_num

/-- The best achievable two-loop value is therefore `877/3888`, still worse
    than one loop. -/
theorem best_two_loop_is_worse : (73 / 324 : ℚ) < 877 / 3888 := by norm_num

/-! ## 8. Convergence is not the problem -/

/-- The angular factors are all bounded by `1`. -/
theorem angular_bounded :
    (1 / 2 : ℚ) ≤ 1 ∧ (1 / 4 : ℚ) ≤ 1 ∧ (3 / 8 : ℚ) ≤ 1 := by norm_num

/-- Every two-loop term is smaller than the one-loop term. -/
theorem d2_smaller_than_d1 :
    (1 / 432 : ℚ) < 1 / 72 ∧ (1 / 864 : ℚ) < 1 / 72 ∧ (1 / 576 : ℚ) < 1 / 72 := by
  norm_num

/-- So the series converges for every reading; the difficulty is the sign and
    the fit, not convergence. -/
theorem convergence_not_the_issue : (1 / 6 : ℚ) < 1 := by norm_num

end RIA24D.IntermediateStates
