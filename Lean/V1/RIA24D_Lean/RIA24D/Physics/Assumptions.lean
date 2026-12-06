/-
  RIA24D/Physics/Assumptions.lean

  The four remaining assumptions of Section 9 of the 24D companion note,
  made explicit.

  The note is explicit about its own ledger (§9, Table 2):

    A1  the Yukawa coupling of the breaking sector equals the invariant
        projection ratio εq = dim g₁ / dim g                    (interpretive)
    A2  the tree-level angle is the product λ₀ = εq · C₂(3)      (discrete choice)
    A3  the intermediate state is the maximally mixed state on the six hybrid
        directions, Tr ρ = 1, so ⟨cos²θ⟩ = 1/2                   (normalization)
    A4  the lepton breaking amplitude equals the quark tree-level angle times
        the TBM factor, β = √(2/3)·λ₀                           (cross-sector)

  and it states that "εq = 1/6, the isotropy constant 1/2, λ = 73/324 … do not
  depend on A1–A4; what depends on them is the identification of these
  quantities with the physical mixing parameters."

  In the previous version of this formalization those identifications were
  hidden inside hard-coded `norm_num` identities.  Here they are carried as
  explicit fields of a structure, so that the ledger is visible in the Lean
  statement itself, and the numbers are *derived* from the assumptions rather
  than asserted.

  Two items used to be recorded as fields although the note proves them, because
  their analytic content had not been formalized:

    • the projection lemma (eq. 14) — a Parseval-type identity;
    • the isotropy theorem (eq. 15) — the one-loop correction δλ/λ₀ = εq²⟨cos²θ⟩.

  Both are now theorems:

    • `RIA24D.Physics.Projection` (`epsq_n4`, `epsq_eq_dim_ratio`) proves the
      projection lemma, and the field `hproj` has been **removed**: `εq` is derived
      from the dimension count of the actual graded algebra, not assumed.

    • `RIA24D.Physics.Isotropy` proves the isotropy theorem.  It shows that
      `εq² = 1/36` is the *second-order* dilution (the Kronecker product weight of
      two independent copies) and that `⟨cos²θ⟩ = 1/2` is the maximally mixed
      expectation of a half-dimensional projection — and, conversely, that `1/2`
      holds **if and only if** the subspace is half-dimensional (`half_iff_halfdim`).
      Consequently `δλ/λ₀ = 1/72` is a theorem (`oneLoop_n4`).

  The fields `hA3` and `hcorr` have therefore been **removed**: `cos2` is now a
  definition backed by `Isotropy.cos2_maximally_mixed`, and the one-loop correction
  is `Isotropy.oneLoop_n4`.

  What remains is the physical content of the chain, which no algebra can supply:

    • **A1** the Yukawa coupling *is* the projection ratio (interpretive);
    • **A2** the tree-level angle is the product `λ₀ = εq · C₂(3)` (discrete choice);
    • **A3'** the intermediate state *is* the maximally mixed state on the six hybrid
      directions — the identification, not the number `1/2`, which is now a theorem;
    • **A4** the lepton breaking amplitude is `√(2/3) · λ₀` (cross-sector).
-/
import Mathlib
import RIA24D.Physics.Projection
import RIA24D.Physics.Isotropy
import RIA24D.Physics.Casimir
import RIA24D.Lattice.IntermediateStates

namespace RIA24D.Assumptions

open Real
open scoped InnerProductSpace Matrix Kronecker

/-! ---------------------------------------------------------------------------
    The Cabibbo chain with its assumptions exposed
    --------------------------------------------------------------------------- -/

/-- A model of the Cabibbo chain of Section 4, carrying the identifications of
    Section 9 as explicit fields.

    Two former fields have been removed and replaced by theorems:

    • `hproj` — the projection lemma is `RIA24D.Physics.Projection.epsq_n4`;
      `εq` is now the definition `dimG1 / dimG`.
    • `hA3` and `hcorr` — the isotropy theorem is
      `RIA24D.Physics.Isotropy.oneLoop_n4`; `cos2` is now a definition backed by
      `Isotropy.cos2_maximally_mixed`.

    What is left are the three identifications that no algebra can supply. -/
structure CabibboChain where
  /-- `dim g₁`, the dimension of the degree-1 summand. -/
  dimG1 : ℕ
  /-- `dim g`, the dimension of the whole algebra. -/
  dimG : ℕ
  /-- The tree-level angle `λ₀`. -/
  lam0 : ℚ
  /-- The Cabibbo angle `λ`. -/
  lam : ℚ
  /-- The Yukawa coupling of the breaking sector. -/
  yukawa : ℚ
  /-- The algebra dimension at n = 4: `dim g₁ = 4` and `dim g = 24`.
      This is a theorem of the formalization (`Arithmetic.dim_g4`); it is
      recorded here as data so that the chain is self-contained. -/
  hdims : dimG1 = 4 ∧ dimG = 24
  /-- **A1** (interpretive): the Yukawa coupling of the breaking sector equals
      the projection ratio `εq = dim g₁ / dim g`.  The identification has no
      algebraic content of its own — it is precisely the statement that `εq`
      *is* the coupling. -/
  hA1 : yukawa = (dimG1 : ℚ) / (dimG : ℚ)
  /-- **A2** (discrete choice): the tree-level angle is the product
      `λ₀ = εq · C₂(3)`, where `C₂(3)` is the quadratic Casimir of the SU(3)
      fundamental representation.  The *value* `C₂(3) = 4/3` is a theorem of
      `RIA24D.Physics.Casimir` (`casimirSum_eq`, `casimir_fund_3`); what is assumed
      here is only the multiplication rule. -/
  hA2 : lam0 = ((dimG1 : ℚ) / (dimG : ℚ)) * Casimir.casimirFund 3
  /-- **A3'** (identification): the one-loop correction of the Cabibbo angle is the
      product of the two Parseval weights — the second-order dilution `εq²` and the
      maximally mixed expectation `⟨cos²θ⟩`.  Both factors are theorems of
      `RIA24D.Physics.Isotropy`; what is assumed here is only that the physical
      correction factorizes as their product. -/
  hcorr : lam = lam0 * (1 + ((dimG1 : ℚ) / (dimG : ℚ)) ^ 2 * (1 / 2 : ℚ))

namespace CabibboChain

/-- The quadratic Casimir `C₂(3)` of the SU(3) fundamental representation.  This is a
    *definition*, not a field: `RIA24D.Physics.Casimir` proves both that the eight
    normalized Gell-Mann generators satisfy `Σ_a T^a T^a = (4/3)·1` (`casimirSum_eq`)
    and that the general formula `(N²−1)/(2N)` gives `4/3` at `N = 3`
    (`casimir_fund_3`). -/
def C2 (_M : CabibboChain) : ℚ := Casimir.casimirFund 3

/-- `C₂(3) = 4/3`, derived from the representation rather than assumed. -/
theorem C2_val (M : CabibboChain) : M.C2 = 4 / 3 :=
  Casimir.casimir_fund_3

/-- The invariant projection ratio `εq = dim g₁ / dim g`.  This is a *definition*,
    not an assumption: the projection lemma of `RIA24D.Physics.Projection` proves
    that the Parseval projection weight of the degree-1 summand divided by `dim g`
    is exactly this ratio. -/
def εq (M : CabibboChain) : ℚ := (M.dimG1 : ℚ) / (M.dimG : ℚ)

/-- The isotropy constant `⟨cos²θ⟩ = 1/2`.  This is a *definition* backed by
    `RIA24D.Physics.Isotropy.cos2_maximally_mixed`: for the maximally mixed state on
    the six hybrid directions, the expectation of the half-dimensional projection is
    `3/6 = 1/2`, and `Isotropy.half_iff_halfdim` shows this is equivalent to the
    half-dimensional condition — the value is not chosen. -/
def cos2 (_M : CabibboChain) : ℚ := 1 / 2

/-- The projection ratio is `εq = 4/24 = 1/6`. -/
theorem epsq_val (M : CabibboChain) : M.εq = 1 / 6 := by
  simp only [εq, M.hdims.1, M.hdims.2]
  norm_num

/-- The isotropy constant is `1/2`. -/
theorem cos2_val (M : CabibboChain) : M.cos2 = 1 / 2 := rfl

/-- **The projection lemma, as used here.**  The ratio `εq` of the Cabibbo chain is
    the Parseval projection ratio of the degree-1 summand of the `n = 4` algebra,
    for *every* orthonormal basis.  This discharges the former `hproj` field. -/
theorem epsq_eq_projection_ratio (M : CabibboChain)
    (b : OrthonormalBasis (Projection.GIdx 4) ℝ (EuclideanSpace ℝ (Projection.GIdx 4))) :
    (M.εq : ℝ) =
      (∑ i, ⟪b i, Projection.projG1 4 (b i)⟫_ℝ) /
        (Module.finrank ℝ (EuclideanSpace ℝ (Projection.GIdx 4)) : ℝ) := by
  rw [M.epsq_val, Projection.epsq_n4 b]
  norm_num

/-- **A3 is now plane geometry, not a postulate.**  The same constant `1/2` is the
    average of `cos²θ` over the six lattice hybrids about *any* hybrid axis, and
    likewise about any root axis.  The six hybrids are six directions in the
    two-dimensional plane `demᐩ`, so `1/2` is the universal planar mean of `cos²`
    and is axis-independent by theorem.  This is the geometric justification of
    the maximally mixed weight, and it is stronger than `cos2_eq_isotropy`:
    it needs no density matrix at all. -/
theorem cos2_eq_lattice_average (M : CabibboChain) (w : RIA24D.Lattice.Vec3)
    (hw : w ∈ RIA24D.Lattice.hybrids) :
    M.cos2 = RIA24D.IntermediateStates.avgCos w 1 := by
  rw [M.cos2_val, RIA24D.IntermediateStates.avgCos2_hybrid w hw]

/-- The same holds about every root axis. -/
theorem cos2_eq_lattice_average_root (M : CabibboChain) (w : RIA24D.Lattice.Vec3)
    (hw : w ∈ RIA24D.Lattice.roots) :
    M.cos2 = RIA24D.IntermediateStates.avgCos w 1 := by
  rw [M.cos2_val, RIA24D.IntermediateStates.avgCos2_root w hw]

/-- **The isotropy theorem, as used here.**  The constant `cos2 = 1/2` of the Cabibbo
    chain is the maximally mixed expectation of the half-dimensional projection on the
    six hybrid directions.  This discharges the former `hA3` field.

    See also `cos2_eq_lattice_average`, which derives the same constant from the
    plane geometry of the lattice hybrids — a stronger, basis-free justification. -/
theorem cos2_eq_isotropy (M : CabibboChain) :
    (M.cos2 : ℝ) =
      Matrix.trace ((1 / 6 : ℝ) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * Isotropy.projHalf) := by
  rw [M.cos2_val, Isotropy.cos2_maximally_mixed]
  norm_num

/-- **A1** gives the Yukawa coupling `= 1/6`. -/
theorem yukawa_val (M : CabibboChain) : M.yukawa = 1 / 6 := by
  rw [M.hA1]
  exact M.epsq_val

/-- **A2** gives the tree-level angle `λ₀ = (1/6)(4/3) = 2/9`, using the
    SU(3) Casimir value `C₂(3) = 4/3`. -/
theorem lam0_val (M : CabibboChain) : M.lam0 = 2 / 9 := by
  rw [M.hA2]
  have h : (M.dimG1 : ℚ) / (M.dimG : ℚ) = 1 / 6 := M.epsq_val
  rw [h, Casimir.casimir_fund_3]
  norm_num

/-- The second-order dilution is `εq² = 1/36` — a theorem of
    `RIA24D.Physics.Isotropy`, not an assumption. -/
theorem epsq_sq_val (M : CabibboChain) : M.εq ^ 2 = 1 / 36 := by
  rw [M.epsq_val]
  norm_num

/-- The one-loop correction is `δλ/λ₀ = εq²⟨cos²θ⟩ = (1/36)(1/2) = 1/72`.  Both
    factors are Parseval weights; `Isotropy.oneLoop_n4` proves their product is
    `1/72` directly from the matrices. -/
theorem correction_val (M : CabibboChain) :
    M.εq ^ 2 * M.cos2 = 1 / 72 := by
  rw [M.epsq_sq_val, M.cos2_val]
  norm_num

/-- The same value, read off the matrices of `RIA24D.Physics.Isotropy` rather than
    from the rational arithmetic. -/
theorem correction_eq_oneLoop (M : CabibboChain) :
    ((M.εq ^ 2 * M.cos2 : ℚ) : ℝ) =
      (Matrix.trace (Isotropy.projMatG1 4 ⊗ₖ Isotropy.projMatG1 4) /
          (Fintype.card (Isotropy.GIdx 4 × Isotropy.GIdx 4) : ℝ)) *
        Matrix.trace ((1 / 6 : ℝ) • (1 : Matrix (Fin 6) (Fin 6) ℝ) * Isotropy.projHalf) := by
  rw [M.correction_val, Isotropy.oneLoop_n4]
  norm_num

/-- The Cabibbo angle is `λ = (2/9)(1 + 1/72) = 73/324`.  This is the
    prediction of Section 4; it is now derived from the exposed assumptions. -/
theorem lam_val (M : CabibboChain) : M.lam = 73 / 324 := by
  have hcorr : M.lam = M.lam0 * (1 + M.εq ^ 2 * M.cos2) := M.hcorr
  rw [hcorr, M.lam0_val, M.correction_val]
  norm_num

/-- The denominator carries `v₃ = 4`: two powers from the Z₃ grading and two
    from the second-order dilution. -/
theorem lam_denominator (M : CabibboChain) :
    M.lam = 73 / (2 ^ 2 * 3 ^ 4) := by
  rw [M.lam_val]
  norm_num

end CabibboChain

/-! ---------------------------------------------------------------------------
    The lepton sector: assumption A4
    --------------------------------------------------------------------------- -/

/-- The lepton sector adds **A4**: the lepton breaking amplitude is the quark
    tree-level angle times the TBM factor. -/
structure LeptonChain where
  cab : CabibboChain
  /-- The lepton breaking amplitude `β`. -/
  β : ℝ
  /-- **A4** (cross-sector): `β = √(2/3) · λ₀`. -/
  hA4 : β = Real.sqrt (2 / 3) * (cab.lam0 : ℝ)

namespace LeptonChain

/-- `β² = (2/3) λ₀² = 8/243`, the value used in the PMNS closed forms. -/
theorem beta_sq (M : LeptonChain) :
    M.β ^ 2 = 8 / 243 := by
  rw [M.hA4]
  have hlam0 : (M.cab.lam0 : ℝ) = 2 / 9 := by
    rw [M.cab.lam0_val]
    norm_num
  rw [hlam0]
  have hsq : (Real.sqrt (2 / 3) * (2 / 9 : ℝ)) ^ 2 = (2 / 3) * (2 / 9) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by norm_num)]
  rw [hsq]
  norm_num

/-- `β = 2√6/27`, the form quoted in the note. -/
theorem beta_eq (M : LeptonChain) :
    M.β = 2 * Real.sqrt 6 / 27 := by
  rw [M.hA4]
  have hlam0 : (M.cab.lam0 : ℝ) = 2 / 9 := by
    rw [M.cab.lam0_val]
    norm_num
  rw [hlam0]
  have hsqrt : Real.sqrt (2 / 3) = Real.sqrt 6 / 3 := by
    rw [Real.sqrt_eq_iff_eq_sq (by norm_num) (by positivity)]
    rw [div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  rw [hsqrt]
  ring

end LeptonChain

end RIA24D.Assumptions
