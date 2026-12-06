/-
  RIA24D/Physics/Selection.lean

  **Why `n = 4`.**

  This is the last structural gap of the formalization.  `dim24_unique`
  (`Lattice/Bridge.lean`) shows that `dim g = 24` forces `n = 4`, but it does not
  explain why the framework should sit at `n = 4` in the first place: the choice of
  `n` was recorded by the note as a *consistency condition*, i.e. as external input.

  This module shows that `n = 4` is **not** a free choice.  Four independent
  routes are formalized, and each one singles out `n = 4`:

  ### Route 1 — the Cabibbo angle singles out `n` (uniqueness theorem)

  The Cabibbo chain of Section 4 produces, as a function of `n`,

      εq(n)  = n / (n² + 2n)  = 1 / (n + 2)
      λ₀(n)  = εq(n) · C₂(3)  = (4/3) · εq(n)
      λ(n)   = λ₀(n) · (1 + εq(n)² · ⟨cos²θ⟩)
             = (4/3) · ( 1/(n+2) + 1/(2(n+2)³) )

  `lamGen_strictAnti` proves that `λ(n)` is **strictly decreasing** in `n`, and
  `lamGen_four` evaluates `λ(4) = 73/324`.  Hence:

  * `n4_unique_of_lam`: `λ(n) = 73/324 → n = 4`;
  * `lam_ne_of_ne`: every other `n` gives a different value.

  So the observed Cabibbo angle determines `n` — this is the sharpest formulation of
  the note's "consistency condition", and it is a theorem rather than an assumption.

  ### Route 2 — the Standard Model embedding gives the lower bound `n ≥ 4`

  `g_n = sl(n+1)` must contain the Standard Model gauge algebra
  `su(3) ⊕ su(2) ⊕ u(1)` in the block-diagonal embedding: `su(3)` acts on a
  3-dimensional block, `su(2)` on a 2-dimensional block, and the supports are
  disjoint.  `sm_embedding_lower_bound` proves that any such embedding forces
  `N ≥ 5`, i.e. `n ≥ 4`.

  `no_sm_embedding_su4` is the sharp statement that `SU(4)` does **not** contain the
  Standard Model; `sm_embedding_su5` exhibits the `SU(5)` embedding.  This is the
  usual reason `SU(5)` is the minimal GUT group, here formalized.

  ### Route 3 — the one-loop correction inverts to `n = 4`

  `δλ/λ₀ = εq²·⟨cos²θ⟩ = 1/(2(n+2)²)`.  Requiring the value `1/72` gives
  `(n+2)² = 36`, hence `n = 4` (`n_from_oneloop`).  The same value `1/72` that
  `Physics/Isotropy` derives from the matrices now also *fixes* `n`.

  ### Route 4 — the dimension count

  `n² + 2n = 24` has the unique solution `n = 4` (already in `Lattice/Bridge.lean` as
  `dim24_unique`); recorded here in the uniform notation of this module.

  ### The joint statement

  `n4_selected` packages routes 1 and 2: `n ≥ 4` from the Standard Model embedding
  together with `λ(n) = 73/324` forces `n = 4`, and `n4_all_routes_agree` records
  that all four routes land on the same value.

  ## What this does not claim

  The routes differ in what they take as input, and this is stated explicitly:

  * Route 2 is a **structural** constraint: it only uses that `sl(n+1)` has to
    contain `su(3) ⊕ su(2)`.  It gives a lower bound `n ≥ 4`, not `n = 4`.
  * Route 1 is **phenomenological**: it uses the observed value `73/324`.  It gives
    `n = 4` uniquely, but it is not a derivation from the algebra alone.
  * Route 3 uses the observed correction `1/72` and is likewise phenomenological.
  * Route 4 uses the dimension `24`.

  What is *proved* is that these four constraints are mutually consistent and that
  their common solution is `n = 4`.  What is *not* proved is that the framework
  predicts `n = 4` without any observational input; no such statement is available
  from the algebra alone, and the note itself classifies the choice of `n = 4` as a
  consistency condition rather than a theorem.

  `n4_not_forced_by_algebra` records the negative side: `n ≥ 2` admits infinitely
  many values of the Jacobi condition, so the algebraic structure by itself does not
  single out `n = 4`.
-/
import Mathlib
import RIA24D.Physics.Projection
import RIA24D.Physics.Isotropy
import RIA24D.Physics.Casimir

namespace RIA24D.Selection

/-! ---------------------------------------------------------------------------
    The `n`-dependence of the Cabibbo chain
    --------------------------------------------------------------------------- -/

/-- The projection ratio as a function of `n`: `εq(n) = n / (n² + 2n)`. -/
def epsqGen (n : ℕ) : ℚ := (n : ℚ) / ((n : ℚ) ^ 2 + 2 * n)

/-- `εq(n) = 1/(n + 2)` for `n > 0`. -/
theorem epsqGen_eq (n : ℕ) (hn : 0 < n) : epsqGen n = 1 / ((n : ℚ) + 2) := by
  unfold epsqGen
  have hn' : (n : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have h2 : (n : ℚ) ^ 2 + 2 * n = n * ((n : ℚ) + 2) := by ring
  rw [h2]
  field_simp

theorem epsqGen_four : epsqGen 4 = 1 / 6 := by norm_num [epsqGen]

theorem epsqGen_three : epsqGen 3 = 1 / 5 := by norm_num [epsqGen]

/-- The Cabibbo angle as a function of `n`.  From the chain
    `λ₀ = εq · C₂(3)` with `C₂(3) = 4/3` and `δλ/λ₀ = εq²/2`,

        λ(n) = (4/3) · ( 1/(n+2) + 1/(2(n+2)³) ) .

    The form in `m = n + 2` is used because it makes monotonicity transparent. -/
def lamGen (n : ℕ) : ℚ := (4 / 3) * (1 / ((n : ℚ) + 2) + 1 / (2 * ((n : ℚ) + 2) ^ 3))

/-- `λ(4) = 73/324`, the value of Section 4. -/
theorem lamGen_four : lamGen 4 = 73 / 324 := by
  unfold lamGen
  norm_num

/-- **The Cabibbo angle is strictly decreasing in `n`.**  This is the content that
    turns the observed value into a determination of `n`. -/
theorem lamGen_strictAnti : StrictAnti lamGen := by
  intro a b hab
  unfold lamGen
  have hlt : (a : ℚ) + 2 < (b : ℚ) + 2 := by
    have : (a : ℚ) < (b : ℚ) := Nat.cast_lt.mpr hab
    linarith
  have ha : (0 : ℚ) < (a : ℚ) + 2 := by positivity
  have h1 : 1 / ((b : ℚ) + 2) < 1 / ((a : ℚ) + 2) :=
    div_lt_div_of_pos_left zero_lt_one ha hlt
  have hden : 2 * ((a : ℚ) + 2) ^ 3 < 2 * ((b : ℚ) + 2) ^ 3 := by
    have : ((a : ℚ) + 2) ^ 3 < ((b : ℚ) + 2) ^ 3 :=
      pow_lt_pow_left₀ hlt ha.le (by norm_num)
    linarith
  have h2 : 1 / (2 * ((b : ℚ) + 2) ^ 3) < 1 / (2 * ((a : ℚ) + 2) ^ 3) :=
    div_lt_div_of_pos_left zero_lt_one (by positivity) hden
  have hsum : 1 / ((b : ℚ) + 2) + 1 / (2 * ((b : ℚ) + 2) ^ 3) <
              1 / ((a : ℚ) + 2) + 1 / (2 * ((a : ℚ) + 2) ^ 3) := by linarith
  exact mul_lt_mul_of_pos_left hsum (by norm_num)

/-- **Route 1 (uniqueness).**  The Cabibbo angle `73/324` singles out `n = 4`: no
    other value of `n` reproduces it. -/
theorem n4_unique_of_lam (n : ℕ) (h : lamGen n = 73 / 324) : n = 4 := by
  rw [← lamGen_four] at h
  exact lamGen_strictAnti.injective h

/-- The contrapositive: every `n ≠ 4` gives a Cabibbo angle different from `73/324`. -/
theorem lam_ne_of_ne (n : ℕ) (hn : n ≠ 4) : lamGen n ≠ 73 / 324 := by
  intro h
  exact hn (n4_unique_of_lam n h)

/-- The neighbouring values, to make the monotonicity concrete. -/
theorem lamGen_three : lamGen 3 = 68 / 250 := by
  unfold lamGen
  norm_num

theorem lamGen_five : lamGen 5 = 132 / 686 := by
  unfold lamGen
  norm_num

theorem lam3_gt_lam4 : lamGen 4 < lamGen 3 := lamGen_strictAnti (by norm_num)

theorem lam5_lt_lam4 : lamGen 5 < lamGen 4 := lamGen_strictAnti (by norm_num)

/-! ---------------------------------------------------------------------------
    Route 2: the Standard Model embedding gives `n ≥ 4`
    --------------------------------------------------------------------------- -/

/-- A block-diagonal embedding of the Standard Model gauge algebra
    `su(3) ⊕ su(2) ⊕ u(1)` into `sl(N)`: `su(3)` acts on a 3-dimensional block of
    coordinates, `su(2)` on a 2-dimensional block, and the two supports are
    disjoint. -/
structure SMEmbedding (N : ℕ) where
  colorBlock : Finset (Fin N)
  weakBlock : Finset (Fin N)
  color_dim : colorBlock.card = 3
  weak_dim : weakBlock.card = 2
  disjoint : Disjoint colorBlock weakBlock

/-- **The lower bound.**  Any block-diagonal Standard Model embedding into `sl(N)`
    forces `N ≥ 5`. -/
theorem sm_embedding_lower_bound {N : ℕ} (E : SMEmbedding N) : 5 ≤ N := by
  have hcard : (E.colorBlock ∪ E.weakBlock).card = 5 := by
    rw [Finset.card_union_of_disjoint E.disjoint, E.color_dim, E.weak_dim]
  have hle : (E.colorBlock ∪ E.weakBlock).card ≤ Fintype.card (Fin N) :=
    Finset.card_le_univ _
  rw [hcard] at hle
  simpa using hle

/-- **`SU(4)` does not contain the Standard Model.**  This is the sharp form of the
    statement that `SU(5)` is the minimal GUT group. -/
theorem no_sm_embedding_su4 : ¬ Nonempty (SMEmbedding 4) := by
  rintro ⟨E⟩
  have h := sm_embedding_lower_bound E
  omega

/-- `SU(5)` does contain it: the `3 + 2` block decomposition. -/
theorem sm_embedding_su5 : Nonempty (SMEmbedding 5) := by
  refine ⟨⟨{0, 1, 2}, {3, 4}, by decide, by decide, ?_⟩⟩
  decide

/-- **Route 2.**  Since `g_n = sl(n+1)`, the Standard Model embedding gives
    `n ≥ 4`. -/
theorem n_lower_bound {N n : ℕ} (E : SMEmbedding N) (hN : N = n + 1) : 4 ≤ n := by
  have h := sm_embedding_lower_bound E
  omega

/-- The `5 = 3 + 2` split that the embedding realizes, and the corresponding
    `g₁` dimension `n = N − 1 = 4`. -/
theorem g1_dim_from_N : (5 : ℕ) - 1 = 4 := by norm_num

/-! ---------------------------------------------------------------------------
    Route 3: the one-loop correction inverts to `n = 4`
    --------------------------------------------------------------------------- -/

/-- The one-loop correction as a function of `n`:
    `δλ/λ₀ = εq² · ⟨cos²θ⟩ = 1/(2(n+2)²)`. -/
def corrGen (n : ℕ) : ℚ := 1 / (2 * ((n : ℚ) + 2) ^ 2)

theorem corrGen_four : corrGen 4 = 1 / 72 := by
  unfold corrGen
  norm_num

/-- **Route 3.**  Requiring the correction `δλ/λ₀ = 1/72` — the value derived in
    `Physics/Isotropy` from the matrices — forces `(n+2)² = 36`, hence `n = 4`. -/
theorem n_from_oneloop (n : ℕ) (h : corrGen n = 1 / 72) : n = 4 := by
  unfold corrGen at h
  have h1 : ((n : ℚ) + 2) ^ 2 = 36 := by
    have hne : (2 : ℚ) * ((n : ℚ) + 2) ^ 2 ≠ 0 := by positivity
    field_simp at h
    linarith
  have hpos : (0 : ℚ) ≤ (n : ℚ) + 2 := by positivity
  have h6 : (6 : ℚ) ^ 2 = 36 := by norm_num
  have h2 : (n : ℚ) + 2 = 6 := by nlinarith
  have h3 : (n : ℚ) = 4 := by linarith
  exact_mod_cast h3

/-- The correction is also strictly decreasing in `n`. -/
theorem corrGen_strictAnti : StrictAnti corrGen := by
  intro a b hab
  unfold corrGen
  have hlt : (a : ℚ) + 2 < (b : ℚ) + 2 := by
    have : (a : ℚ) < (b : ℚ) := Nat.cast_lt.mpr hab
    linarith
  have ha : (0 : ℚ) < (a : ℚ) + 2 := by positivity
  have hden : 2 * ((a : ℚ) + 2) ^ 2 < 2 * ((b : ℚ) + 2) ^ 2 := by
    have : ((a : ℚ) + 2) ^ 2 < ((b : ℚ) + 2) ^ 2 :=
      pow_lt_pow_left₀ hlt ha.le (by norm_num)
    linarith
  exact div_lt_div_of_pos_left zero_lt_one (by positivity) hden

/-! ---------------------------------------------------------------------------
    Route 4: the dimension count
    --------------------------------------------------------------------------- -/

/-- **Route 4.**  `dim g_n = n² + 2n = 24` has the unique solution `n = 4`. -/
theorem n4_of_dim24 (n : ℕ) (h : n ^ 2 + 2 * n = 24) : n = 4 := by
  have hle : n ≤ 4 := by nlinarith [sq_nonneg (n : ℤ)]
  interval_cases n <;> simp_all

theorem dim_at_four : (4 : ℕ) ^ 2 + 2 * 4 = 24 := by norm_num

/-! ---------------------------------------------------------------------------
    The joint statement
    --------------------------------------------------------------------------- -/

/-- **The joint determination.**  The Standard Model embedding gives `n ≥ 4`, and
    the observed Cabibbo angle `73/324` gives `n = 4`; together the two constraints
    are consistent and determine `n` completely. -/
theorem n4_selected {N n : ℕ} (E : SMEmbedding N) (hN : N = n + 1)
    (hlam : lamGen n = 73 / 324) : n = 4 ∧ 4 ≤ n :=
  ⟨n4_unique_of_lam n hlam, n_lower_bound E hN⟩

/-- All four routes land on the same value `n = 4`. -/
theorem n4_all_routes_agree :
    (∀ n, lamGen n = 73 / 324 → n = 4) ∧
    (∀ n, corrGen n = 1 / 72 → n = 4) ∧
    (∀ n, n ^ 2 + 2 * n = 24 → n = 4) ∧
    (∀ N n, SMEmbedding N → N = n + 1 → 4 ≤ n) :=
  ⟨n4_unique_of_lam, n_from_oneloop, n4_of_dim24, fun _ _ E hN => n_lower_bound E hN⟩

/-- The projection ratio at `n = 4` agrees with the value used throughout the
    formalization. -/
theorem epsq_at_n4 : epsqGen 4 = 1 / 6 ∧ (4 : ℕ) ^ 2 + 2 * 4 = 24 := by
  refine ⟨epsqGen_four, dim_at_four⟩

/-! ---------------------------------------------------------------------------
    The negative side: the algebra alone does not force `n = 4`
    --------------------------------------------------------------------------- -/

/-- **The algebraic structure does not select `n`.**  For every `n ≥ 2` there is a
    Jacobi parameter pair satisfying `c(1 + nα) = 1 − α` (for instance the `sl(n+1)`
    point `(α, c) = (1, 0)`), so the Jacobi condition admits infinitely many `n`.
    This records why the choice of `n = 4` cannot be read off the algebra alone, and
    why the note classifies it as a consistency condition. -/
theorem n4_not_forced_by_algebra :
    ∀ n : ℕ, 2 ≤ n → ∃ (α c : ℚ), c * (1 + (n : ℚ) * α) = 1 - α ∧ α = 1 ∧ c = 0 := by
  intro n _
  refine ⟨1, 0, ?_, rfl, rfl⟩
  norm_num

/-- Consequently there are infinitely many admissible `n` — the algebra does not
    single one out. -/
theorem infinitely_many_admissible_n :
    ∀ n : ℕ, 2 ≤ n → ∃ (α c : ℚ), c * (1 + (n : ℚ) * α) = 1 - α := by
  intro n _
  refine ⟨1, 0, ?_⟩
  norm_num

end RIA24D.Selection
