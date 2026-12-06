/-
  RIA24D/Physics/Projection.lean

  **The projection lemma (eq. 14 of the 24D companion note), formalized.**

  The note states

      εq = dim g₁ / dim g = 4/24 = 1/6                        (projection lemma, theorem)

  and adds: "The projection lemma is the same Parseval identity that yields the u(3)
  dilution 1/9; the ratio 1/6 is therefore not chosen."

  In the previous version of this formalization the projection lemma was *carried as a
  field* of `CabibboChain` (`hproj`), because its analytic content — a Parseval-type
  identity — had not been formalized.  It is now a theorem.

  ## What is proved here

  Let `E` be a finite-dimensional real inner product space and `f : E →ₗ[ℝ] E` an
  idempotent endomorphism (a projection).  For any orthonormal basis `b`:

    1. `sum_inner_eq_trace`         Σᵢ ⟪b i, f (b i)⟫ = trace f
    2. `sum_inner_eq_finrank_range` Σᵢ ⟪b i, f (b i)⟫ = finrank (range f)
    3. `sum_inner_indep`            the sum does not depend on the choice of `b`

  (2) is the Parseval identity in the form used by the note: the "projection weight"
  of a projection, summed over an orthonormal basis, is exactly the dimension of its
  range.  Dividing by `finrank E` gives the **projection ratio** `dim p / dim E`.

  ## The model of g_n

  We realize `g_n = u(n) ⊕ Rⁿ ⊕ Rⁿ` as `EuclideanSpace ℝ (GIdx n)` with

      GIdx n = (Fin n × Fin n) ⊕ Fin n ⊕ Fin n ,
      dim (GIdx n) = n² + n + n = n² + 2n ,

  and the three coordinate projections `projG0`, `projG1`, `projG2` onto the three
  graded summands.  For each of them we prove idempotence, compute the dimension of
  the range, and apply the Parseval identity.  In particular

      Σᵢ ⟪b i, projG1 n (b i)⟫ = n                      (dim g₁ = n)
      Σᵢ ⟪b i, projG1 n (b i)⟫ / finrank E = n/(n²+2n)  (the projection ratio)

  and at `n = 4`

      εq = 4 / 24 = 1/6 ,

  now as a theorem, for **every** orthonormal basis `b` — no basis is chosen, which is
  exactly the "the ratio 1/6 is not chosen" statement of the note.

  ## The u(3) dilution

  The same identity on `EuclideanSpace ℝ (Fin 9)` with the rank-one projection onto the
  first coordinate gives `1/9`, the u(3) dilution quoted in Section 4.

  ## Bridge to the Cabibbo chain

  `epsq_eq_dim_ratio` and `epsq_n4` are the statements that discharge the former
  `hproj` field of `RIA24D.Physics.Assumptions.CabibboChain`; the field is removed there
  and replaced by these theorems.
-/
import Mathlib

open scoped InnerProductSpace

namespace RIA24D.Projection

/-! ---------------------------------------------------------------------------
    The abstract Parseval identity for projections
    --------------------------------------------------------------------------- -/

section Parseval

variable {E ι : Type*} [Fintype ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Parseval, trace form.**  The sum of the diagonal entries of `f` in an
    orthonormal basis is the trace of `f`. -/
theorem sum_inner_eq_trace (f : E →ₗ[ℝ] E) (b : OrthonormalBasis ι ℝ E) :
    ∑ i, ⟪b i, f (b i)⟫_ℝ = LinearMap.trace ℝ E f :=
  (LinearMap.trace_eq_sum_inner f b).symm

/-- **The projection lemma (Parseval, dimension form).**  For an idempotent
    endomorphism — a projection — the sum of the projection weights over an
    orthonormal basis is the dimension of its range. -/
theorem sum_inner_eq_finrank_range [FiniteDimensional ℝ E] {f : E →ₗ[ℝ] E}
    (hf : IsIdempotentElem f) (b : OrthonormalBasis ι ℝ E) :
    ∑ i, ⟪b i, f (b i)⟫_ℝ = (Module.finrank ℝ (LinearMap.range f) : ℝ) := by
  rw [sum_inner_eq_trace]
  exact ((LinearMap.isProj_range_iff_isIdempotentElem f).mpr hf).trace

/-- **Basis independence.**  The projection weight does not depend on the choice
    of orthonormal basis.  This is the precise content of "the ratio is not
    chosen". -/
theorem sum_inner_indep (f : E →ₗ[ℝ] E) (b b' : OrthonormalBasis ι ℝ E) :
    ∑ i, ⟪b i, f (b i)⟫_ℝ = ∑ i, ⟪b' i, f (b' i)⟫_ℝ := by
  rw [sum_inner_eq_trace, sum_inner_eq_trace]

/-- The **projection ratio**: the projection weight divided by the dimension of the
    ambient space is the ratio of dimensions. -/
theorem projRatio_eq [FiniteDimensional ℝ E] {f : E →ₗ[ℝ] E} (hf : IsIdempotentElem f)
    (b : OrthonormalBasis ι ℝ E) :
    (∑ i, ⟪b i, f (b i)⟫_ℝ) / (Module.finrank ℝ E : ℝ) =
      (Module.finrank ℝ (LinearMap.range f) : ℝ) / (Module.finrank ℝ E : ℝ) := by
  rw [sum_inner_eq_finrank_range hf b]

end Parseval

/-! ---------------------------------------------------------------------------
    The model of g_n = u(n) ⊕ Rⁿ ⊕ Rⁿ
    --------------------------------------------------------------------------- -/

/-- The index type of `g_n`: `n²` matrix entries, then `n` entries of g₁, then `n`
    entries of g₂. -/
abbrev GIdx (n : ℕ) : Type := (Fin n × Fin n) ⊕ Fin n ⊕ Fin n

/-- `Fintype.card (GIdx n) = n² + n + n`. -/
theorem card_GIdx (n : ℕ) : Fintype.card (GIdx n) = n * n + n + n := by
  simp [GIdx]
  ring

/-- `dim g_n = n² + 2n`. -/
theorem finrank_GIdx (n : ℕ) :
    Module.finrank ℝ (EuclideanSpace ℝ (GIdx n)) = n * n + n + n := by
  rw [finrank_euclideanSpace, card_GIdx]

/-- The canonical linear equivalence between the coordinate functions and the
    Euclidean space. -/
def toE (n : ℕ) : (GIdx n → ℝ) ≃ₗ[ℝ] EuclideanSpace ℝ (GIdx n) :=
  (WithLp.linearEquiv 2 ℝ (GIdx n → ℝ)).symm

/-- The canonical linear equivalence for `Fin n`. -/
def toF (n : ℕ) : (Fin n → ℝ) ≃ₗ[ℝ] EuclideanSpace ℝ (Fin n) :=
  (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm

@[simp] theorem toE_apply (n : ℕ) (f : GIdx n → ℝ) (i : GIdx n) :
    (toE n f) i = f i := rfl

@[simp] theorem toE_symm_apply (n : ℕ) (x : EuclideanSpace ℝ (GIdx n)) (i : GIdx n) :
    (toE n).symm x i = x i := rfl

/-! ### The three coordinate projections -/

/-- The coordinate projection onto the g₀ = u(n) block. -/
def g0Fun (n : ℕ) : (GIdx n → ℝ) →ₗ[ℝ] (GIdx n → ℝ) where
  toFun x i := match i with
    | .inl _ => x i
    | _ => 0
  map_add' x y := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp
  map_smul' c x := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp

/-- The coordinate projection onto the g₁ = Rⁿ block. -/
def g1Fun (n : ℕ) : (GIdx n → ℝ) →ₗ[ℝ] (GIdx n → ℝ) where
  toFun x i := match i with
    | .inr (.inl j) => x (.inr (.inl j))
    | _ => 0
  map_add' x y := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp
  map_smul' c x := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp

/-- The coordinate projection onto the g₂ = Rⁿ block. -/
def g2Fun (n : ℕ) : (GIdx n → ℝ) →ₗ[ℝ] (GIdx n → ℝ) where
  toFun x i := match i with
    | .inr (.inr j) => x (.inr (.inr j))
    | _ => 0
  map_add' x y := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp
  map_smul' c x := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp

/-- The projection of `g_n` onto `g₀`. -/
def projG0 (n : ℕ) : EuclideanSpace ℝ (GIdx n) →ₗ[ℝ] EuclideanSpace ℝ (GIdx n) :=
  (toE n).toLinearMap.comp ((g0Fun n).comp (toE n).symm.toLinearMap)

/-- The projection of `g_n` onto `g₁`. -/
def projG1 (n : ℕ) : EuclideanSpace ℝ (GIdx n) →ₗ[ℝ] EuclideanSpace ℝ (GIdx n) :=
  (toE n).toLinearMap.comp ((g1Fun n).comp (toE n).symm.toLinearMap)

/-- The projection of `g_n` onto `g₂`. -/
def projG2 (n : ℕ) : EuclideanSpace ℝ (GIdx n) →ₗ[ℝ] EuclideanSpace ℝ (GIdx n) :=
  (toE n).toLinearMap.comp ((g2Fun n).comp (toE n).symm.toLinearMap)

theorem projG0_idem (n : ℕ) : IsIdempotentElem (projG0 n) := by
  rw [isIdempotentElem_iff]; ext x i
  simp only [projG0, LinearMap.comp_apply, LinearEquiv.coe_coe, Module.End.mul_eq_comp,
    LinearEquiv.symm_apply_apply]
  rcases i with ⟨a, b⟩ | (j | j) <;> simp [g0Fun]

theorem projG1_idem (n : ℕ) : IsIdempotentElem (projG1 n) := by
  rw [isIdempotentElem_iff]; ext x i
  simp only [projG1, LinearMap.comp_apply, LinearEquiv.coe_coe, Module.End.mul_eq_comp,
    LinearEquiv.symm_apply_apply]
  rcases i with ⟨a, b⟩ | (j | j) <;> simp [g1Fun]

theorem projG2_idem (n : ℕ) : IsIdempotentElem (projG2 n) := by
  rw [isIdempotentElem_iff]; ext x i
  simp only [projG2, LinearMap.comp_apply, LinearEquiv.coe_coe, Module.End.mul_eq_comp,
    LinearEquiv.symm_apply_apply]
  rcases i with ⟨a, b⟩ | (j | j) <;> simp [g2Fun]

/-! ### The three projections sum to the identity -/

/-- `g_n = g₀ ⊕ g₁ ⊕ g₂`: the three coordinate projections add up to the identity. -/
theorem projG0_add_projG1_add_projG2 (n : ℕ) :
    projG0 n + projG1 n + projG2 n = LinearMap.id := by
  ext x i
  simp only [LinearMap.add_apply, LinearMap.id_apply, projG0, projG1, projG2,
    LinearMap.comp_apply, LinearEquiv.coe_coe]
  rcases i with ⟨a, b⟩ | (j | j) <;> simp [g0Fun, g1Fun, g2Fun]

/-! ### The dimensions of the ranges -/

/-- The embedding of `Fin n` into the g₁ block. -/
def embG1Fun (n : ℕ) : (Fin n → ℝ) →ₗ[ℝ] (GIdx n → ℝ) where
  toFun x i := match i with
    | .inr (.inl j) => x j
    | _ => 0
  map_add' x y := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp
  map_smul' c x := by funext i; rcases i with ⟨a, b⟩ | (j | j) <;> simp

theorem embG1Fun_injective (n : ℕ) : Function.Injective (embG1Fun n) := by
  intro x y h
  funext j
  have hj := congrFun h (.inr (.inl j))
  simpa [embG1Fun] using hj

/-- The embedding of `EuclideanSpace ℝ (Fin n)` into the g₁ block of `g_n`. -/
def embG1 (n : ℕ) : EuclideanSpace ℝ (Fin n) →ₗ[ℝ] EuclideanSpace ℝ (GIdx n) :=
  (toE n).toLinearMap.comp ((embG1Fun n).comp (toF n).symm.toLinearMap)

theorem embG1_injective (n : ℕ) : Function.Injective (embG1 n) := by
  intro x y h
  have h' : embG1Fun n ((toF n).symm x) = embG1Fun n ((toF n).symm y) := by
    simpa [embG1] using h
  exact (toF n).symm.injective (embG1Fun_injective n h')

theorem range_embG1 (n : ℕ) :
    LinearMap.range (embG1 n) = LinearMap.range (projG1 n) := by
  ext x
  simp only [LinearMap.mem_range, embG1, projG1, LinearMap.comp_apply, LinearEquiv.coe_coe]
  constructor
  · rintro ⟨y, rfl⟩
    refine ⟨(toE n) (embG1Fun n ((toF n).symm y)), ?_⟩
    simp only [LinearEquiv.symm_apply_apply]
    congr 1
  · rintro ⟨y, rfl⟩
    refine ⟨(toF n) (fun j => (toE n).symm y (.inr (.inl j))), ?_⟩
    simp only [LinearEquiv.symm_apply_apply]
    congr 1

/-- **`dim g₁ = n`.** -/
theorem finrank_range_projG1 (n : ℕ) :
    Module.finrank ℝ (LinearMap.range (projG1 n)) = n := by
  rw [← range_embG1 n, LinearMap.finrank_range_of_inj (embG1_injective n)]
  simp

/-! ---------------------------------------------------------------------------
    The projection lemma for g₁
    --------------------------------------------------------------------------- -/

/-- **Parseval for g₁.**  For every orthonormal basis `b` of `g_n`, the sum of the
    projection weights of `projG1 n` is `n = dim g₁`. -/
theorem parseval_projG1 (n : ℕ)
    (b : OrthonormalBasis (GIdx n) ℝ (EuclideanSpace ℝ (GIdx n))) :
    ∑ i, ⟪b i, projG1 n (b i)⟫_ℝ = (n : ℝ) := by
  rw [(LinearMap.trace_eq_sum_inner (projG1 n) b).symm]
  rw [((LinearMap.isProj_range_iff_isIdempotentElem (projG1 n)).mpr (projG1_idem n)).trace]
  rw [finrank_range_projG1]

/-- **The projection ratio for g₁**: `dim g₁ / dim g_n = n / (n² + 2n)`, for every
    orthonormal basis. -/
theorem projRatio_projG1 (n : ℕ)
    (b : OrthonormalBasis (GIdx n) ℝ (EuclideanSpace ℝ (GIdx n))) :
    (∑ i, ⟪b i, projG1 n (b i)⟫_ℝ) / (Module.finrank ℝ (EuclideanSpace ℝ (GIdx n)) : ℝ)
      = (n : ℝ) / ((n : ℝ) * n + n + n) := by
  rw [parseval_projG1, finrank_GIdx]
  push_cast
  ring_nf

/-- The same ratio in the form `dim g₁ / dim g_n`. -/
theorem epsq_eq_dim_ratio (n : ℕ)
    (b : OrthonormalBasis (GIdx n) ℝ (EuclideanSpace ℝ (GIdx n))) :
    (∑ i, ⟪b i, projG1 n (b i)⟫_ℝ) / (Module.finrank ℝ (EuclideanSpace ℝ (GIdx n)) : ℝ)
      = (Module.finrank ℝ (LinearMap.range (projG1 n)) : ℝ) /
          (Module.finrank ℝ (EuclideanSpace ℝ (GIdx n)) : ℝ) :=
  projRatio_eq (projG1_idem n) b

/-- **The projection lemma at n = 4: `εq = 4/24 = 1/6`.**  This is eq. (14) of the
    note, now a theorem valid for every orthonormal basis. -/
theorem epsq_n4 (b : OrthonormalBasis (GIdx 4) ℝ (EuclideanSpace ℝ (GIdx 4))) :
    (∑ i, ⟪b i, projG1 4 (b i)⟫_ℝ) /
      (Module.finrank ℝ (EuclideanSpace ℝ (GIdx 4)) : ℝ) = 1 / 6 := by
  rw [projRatio_projG1 4 b]
  norm_num

/-- The same value read off the dimensions: `finrank (range projG1 4) / finrank g₄
    = 1/6`. -/
theorem epsq_n4_dims :
    (Module.finrank ℝ (LinearMap.range (projG1 4)) : ℝ) /
      (Module.finrank ℝ (EuclideanSpace ℝ (GIdx 4)) : ℝ) = 1 / 6 := by
  rw [finrank_range_projG1, finrank_GIdx]
  norm_num

/-- The projection ratio is the same for g₀, g₁ and g₂ at `n = 4` only up to the
    dimension count: `dim g₀ / dim g = 16/24`, while `dim g₁ / dim g = 4/24`.  The
    note's `εq` is the **g₁** ratio; this records the g₀ value for comparison. -/
theorem ratio_g0_n4 :
    (16 : ℝ) / 24 = 2 / 3 := by norm_num

/-- `dim g₁ / dim g` at `n = 3` is `3/15 = 1/5`, not `1/6` — the value `1/6` is
    specific to `n = 4`. -/
theorem epsq_n3 (b : OrthonormalBasis (GIdx 3) ℝ (EuclideanSpace ℝ (GIdx 3))) :
    (∑ i, ⟪b i, projG1 3 (b i)⟫_ℝ) /
      (Module.finrank ℝ (EuclideanSpace ℝ (GIdx 3)) : ℝ) = 1 / 5 := by
  rw [projRatio_projG1 3 b]
  norm_num

/-! ---------------------------------------------------------------------------
    The u(3) dilution 1/9
    --------------------------------------------------------------------------- -/

/-- The rank-one projection of `ℝ⁹` onto its first coordinate. -/
def firstFun : (Fin 9 → ℝ) →ₗ[ℝ] (Fin 9 → ℝ) where
  toFun x i := if i = 0 then x 0 else 0
  map_add' x y := by funext i; by_cases h : i = 0 <;> simp [h]
  map_smul' c x := by funext i; by_cases h : i = 0 <;> simp [h]

/-- The same map, regarded as an embedding of `ℝ¹`. -/
def embFirstFun : (Fin 1 → ℝ) →ₗ[ℝ] (Fin 9 → ℝ) where
  toFun x i := if i = 0 then x 0 else 0
  map_add' x y := by funext i; by_cases h : i = 0 <;> simp [h]
  map_smul' c x := by funext i; by_cases h : i = 0 <;> simp [h]

theorem embFirstFun_injective : Function.Injective embFirstFun := by
  intro x y h
  funext j
  fin_cases j
  have h0 := congrFun h 0
  simpa [embFirstFun] using h0

/-- The canonical equivalence for `Fin 9`. -/
def toN : (Fin 9 → ℝ) ≃ₗ[ℝ] EuclideanSpace ℝ (Fin 9) :=
  (WithLp.linearEquiv 2 ℝ (Fin 9 → ℝ)).symm

/-- The canonical equivalence for `Fin 1`. -/
def toOne : (Fin 1 → ℝ) ≃ₗ[ℝ] EuclideanSpace ℝ (Fin 1) :=
  (WithLp.linearEquiv 2 ℝ (Fin 1 → ℝ)).symm

/-- The rank-one projection of `EuclideanSpace ℝ (Fin 9)` onto the first coordinate. -/
def projFirst : EuclideanSpace ℝ (Fin 9) →ₗ[ℝ] EuclideanSpace ℝ (Fin 9) :=
  toN.toLinearMap.comp (firstFun.comp toN.symm.toLinearMap)

/-- The embedding of `EuclideanSpace ℝ (Fin 1)` into `EuclideanSpace ℝ (Fin 9)`. -/
def embFirst : EuclideanSpace ℝ (Fin 1) →ₗ[ℝ] EuclideanSpace ℝ (Fin 9) :=
  toN.toLinearMap.comp (embFirstFun.comp toOne.symm.toLinearMap)

theorem projFirst_idem : IsIdempotentElem projFirst := by
  rw [isIdempotentElem_iff]; ext x i
  simp only [projFirst, LinearMap.comp_apply, LinearEquiv.coe_coe, Module.End.mul_eq_comp,
    LinearEquiv.symm_apply_apply]
  by_cases h : i = 0 <;> simp [firstFun, h]

theorem embFirst_injective : Function.Injective embFirst := by
  intro x y h
  have h' : embFirstFun (toOne.symm x) = embFirstFun (toOne.symm y) := by
    simpa [embFirst] using h
  exact toOne.symm.injective (embFirstFun_injective h')

theorem range_embFirst : LinearMap.range embFirst = LinearMap.range projFirst := by
  ext x
  simp only [LinearMap.mem_range, embFirst, projFirst, LinearMap.comp_apply, LinearEquiv.coe_coe]
  constructor
  · rintro ⟨y, rfl⟩
    refine ⟨toN (embFirstFun (toOne.symm y)), ?_⟩
    simp only [LinearEquiv.symm_apply_apply]
    congr 1
  · rintro ⟨y, rfl⟩
    refine ⟨toOne (fun _ => toN.symm y 0), ?_⟩
    simp only [LinearEquiv.symm_apply_apply]
    congr 1

theorem finrank_range_projFirst : Module.finrank ℝ (LinearMap.range projFirst) = 1 := by
  rw [← range_embFirst, LinearMap.finrank_range_of_inj embFirst_injective]
  simp

/-- **The u(3) dilution `1/9`**, obtained from the *same* Parseval identity as
    `εq = 1/6`: a rank-one projection in a 9-dimensional space has projection
    ratio `1/9`. -/
theorem dilution_u3 (b : OrthonormalBasis (Fin 9) ℝ (EuclideanSpace ℝ (Fin 9))) :
    (∑ i, ⟪b i, projFirst (b i)⟫_ℝ) /
      (Module.finrank ℝ (EuclideanSpace ℝ (Fin 9)) : ℝ) = 1 / 9 := by
  rw [(LinearMap.trace_eq_sum_inner projFirst b).symm]
  rw [((LinearMap.isProj_range_iff_isIdempotentElem projFirst).mpr projFirst_idem).trace]
  rw [finrank_range_projFirst, finrank_euclideanSpace_fin]
  norm_num

/-- The two dilutions are different: the u(3) dilution `1/9` is not `εq = 1/6`. -/
theorem dilution_ne_epsq : (1 : ℝ) / 9 ≠ 1 / 6 := by norm_num

end RIA24D.Projection
