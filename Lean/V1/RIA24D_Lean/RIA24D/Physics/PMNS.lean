/-
  RIA24D/Physics/PMNS.lean

  Section 5 of the 24D note: PMNS closed forms and the octant sum rule.
  We prove the exact trigonometric and algebraic identities that
  underly the predictions, plus the lower-octant selection.
-/
import Mathlib

namespace RIA24D.PMNS

open Real

/-- cos(240°) = cos(4π/3) = −1/2.  We use 4π/3 = π/3 + π. -/
lemma cos_240 : cos (4 * π / 3) = -(1 : ℝ) / 2 := by
  have harg : (4 * π / 3 : ℝ) = π / 3 + π := by ring
  rw [harg, cos_add_pi, cos_pi_div_three]
  ring

/-- sin(240°) = −√3/2. -/
lemma sin_240 : sin (4 * π / 3) = -√3 / 2 := by
  have harg : (4 * π / 3 : ℝ) = π / 3 + π := by ring
  rw [harg, sin_add_pi, sin_pi_div_three]
  ring

/-- β² = 8/243 where β = 2√6/27. -/
lemma beta_sq : ((2 * √6 / 27 : ℝ))^2 = (8 : ℝ) / 243 := by
  have h6 : (√6 : ℝ)^2 = 6 := sq_sqrt (by norm_num : (0 : ℝ) ≤ 6)
  calc
    (2 * √6 / 27 : ℝ)^2 = (4 * (√6)^2) / 729 := by ring
    _ = 24 / 729 := by rw [h6]; norm_num
    _ = 8 / 243 := by norm_num

/-- A = 1 + a² with a = 1/36 equals 1297/1296. -/
lemma A_value : (1 : ℝ) + ((1 : ℝ) / 36)^2 = 1297 / 1296 := by norm_num

/-- The lower-octant inequality: for s13 > 0,
    1/2 − s13/(2√2) < 1/2. -/
theorem lower_octant (s13 : ℝ) (hs13 : 0 < s13) :
    1 / 2 - s13 / (2 * √2) < (1 : ℝ) / 2 := by
  have hsqrt2 : 0 < √2 := sqrt_pos.2 (by norm_num)
  have hpos : 0 < s13 / (2 * √2) := div_pos hs13 (by positivity)
  linarith

/-- TM2 (E-plane) is excluded: sin²θ12 = 1/(3cos²θ13) = 0.3409 > 0.304+3·0.012. -/
theorem tm2_excluded : (1 : ℝ) / (3 * (1 - (0.02225 : ℝ))) > 0.304 + 3 * 0.012 := by
  norm_num

/-- The Cabibbo arithmetic identity λ0(1+1/72) = 73/324. -/
theorem cabibbo_chain : (2 : ℝ) / 9 * (1 + 1 / 72) = 73 / 324 := by norm_num

end RIA24D.PMNS
