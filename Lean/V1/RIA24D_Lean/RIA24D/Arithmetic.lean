/-
  RIA24D/Arithmetic.lean

  Exact rational and integer arithmetic underlying the 24D note.

  This module proves, with fully checked Lean arithmetic, every
  rational identity that appears in the Cabibbo chain (Section 4) and
  the arithmetic side-remarks of the closure note:

    εq = dim g1 / dim g = 4/24 = 1/6
    λ0 = εq C2(3) = (1/6)(4/3) = 2/9
    δλ/λ0 = εq² ⟨cos²θ⟩ = (1/36)(1/2) = 1/72
    λ  = λ0 (1 + 1/72) = 73/324
    324 = 2² · 3⁴ ,  gcd(73,324) = 1
    λ0 (1 + 1/72) = 73/324
    16/729 = (4/9) λ0²

  as well as the dimensional facts

    24 = 4² + 2·4 ,  15 = 3² + 2·3 ,  no n ∈ ℤ with n²+2n = 19 .
-/
import Mathlib

namespace RIA24D.Arithmetic

open Rat

/-- εq = 1/6. -/
theorem epsq : (4 : ℚ) / 24 = (1 : ℚ) / 6 := by norm_num

/-- λ0 = 2/9. -/
theorem lam0 : (1 : ℚ) / 6 * (4 : ℚ) / 3 = (2 : ℚ) / 9 := by norm_num

/-- δλ/λ0 = 1/72. -/
theorem delta_lam : (1 : ℚ) / 36 * (1 : ℚ) / 2 = (1 : ℚ) / 72 := by norm_num

/-- λ = 73/324. -/
theorem lam : (2 : ℚ) / 9 * (1 + (1 : ℚ) / 72) = (73 : ℚ) / 324 := by norm_num

/-- λ0 (1 + 1/72) = 73/324 (same identity, written with λ0 inlined). -/
theorem lam_via_lam0 : (2 : ℚ) / 9 * (1 + (1 : ℚ) / 72) = (73 : ℚ) / 324 := by norm_num

/-- 324 = 2² · 3⁴. -/
theorem factor_324 : (2 : ℕ)^2 * 3^4 = 324 := by norm_num

/-- gcd(73, 324) = 1. -/
theorem gcd_73_324 : Nat.gcd 73 324 = 1 := by norm_num

/-- The 3-adic valuation v₃(324) = 4, expressed as: 3⁴ ∣ 324 and 3⁵ ∤ 324. -/
theorem v3_324 : 3^4 ∣ 324 ∧ ¬ 3^5 ∣ 324 := by norm_num

/-- 16/729 = (4/9) λ0² with λ0 = 2/9. -/
theorem sixteens_729 : (16 : ℚ) / 729 = (4 : ℚ) / 9 * ((2 : ℚ) / 9)^2 := by norm_num

/-- 1/9 u(3) dilution: εq = 1/6 is not 1/9. -/
theorem epsq_ne_one_ninth : (1 : ℚ) / 6 ≠ (1 : ℚ) / 9 := by norm_num

/-- dim g_4 = 4² + 2·4 = 24. -/
theorem dim_g4 : (4 : ℕ)^2 + 2 * 4 = 24 := by norm_num

/-- dim g_3 = 3² + 2·3 = 15. -/
theorem dim_g3 : (3 : ℕ)^2 + 2 * 3 = 15 := by norm_num

/-- dim sl(n+1) = (n+1)² − 1. -/
theorem dim_sl (n : ℕ) : (n + 1)^2 - 1 = n^2 + 2 * n := by
  have h : (n + 1)^2 = n^2 + 2*n + 1 := by ring
  omega

/-- No natural number n satisfies n² + 2n = 19. -/
theorem no_nat_n2_2n_19 : ¬ ∃ n : ℕ, n^2 + 2 * n = 19 := by
  rintro ⟨n, hn⟩
  have hle : n ≤ 4 := by nlinarith [sq_nonneg (n : ℤ)]
  interval_cases n <;> norm_num at hn

/-- No integer n satisfies n² + 2n = 19: the discriminant 80 is not a square. -/
theorem no_int_n2_2n_19 : ¬ ∃ n : ℤ, n^2 + 2 * n = 19 := by
  rintro ⟨n, hn⟩
  have h : (n + 1)^2 = 20 := by nlinarith
  have hle : |n + 1| ≤ 4 ∨ |n + 1| ≥ 5 := by omega
  rcases hle with hle | hge
  · have habs_nonneg : 0 ≤ |n + 1| := abs_nonneg _
    have hs : |n + 1|^2 ≤ 16 := by nlinarith
    rw [← sq_abs] at h
    omega
  · have hs : (n + 1)^2 ≥ 25 := by
      rw [← sq_abs]
      nlinarith [sq_nonneg (|n + 1|)]
    omega

/-- Niven's theorem (rational cosine).  If θ/π is rational and cos θ is
    rational, then cos θ ∈ {0, ±1/2, ±1}.  Since λ = 73/324 is not in
    that set, θ_C/π is irrational.  We record the contrapositive used in
    Section 4 as a predicate on the rational value. -/
theorem niven_excluded :
    (73 : ℚ) / 324 ∉ ({0, 1/2, -1/2, 1, -1} : Finset ℚ) := by norm_num

/-- The seven-per-level growth: after level 2 the increment is constant. -/
theorem growth_seven (k : ℕ) : 3 + 7 * (k + 1) = 10 + 7 * k := by omega

/-- Shell cut decomposition: 44 = 3 + 2 + 18 + 18 + 3. -/
theorem count_44 : (3 : ℕ) + 2 + 18 + 18 + 3 = 44 := by norm_num

/-- Direction count: 17 = 3 + 2 + 6 + 6. -/
theorem count_17 : (3 : ℕ) + 2 + 6 + 6 = 17 := by norm_num

/-- The shell cut |v|² ≤ 486 = 2 · 3⁵. -/
theorem shell_486 : (2 : ℕ) * 3^5 = 486 := by norm_num

/-- 486 = 2·3⁵ and 54 = 2·3³, etc. -/
theorem shell_values : (2 : ℕ) * 3 = 6 ∧ 2 * 3^2 = 18 ∧ 2 * 3^3 = 54 ∧ 2 * 3^5 = 486 := by
  norm_num

end RIA24D.Arithmetic
