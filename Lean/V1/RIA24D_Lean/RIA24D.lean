/-
  RIA24D — Lean formalization of the 24D companion note.

  Entry point importing every formalized section:
    §2  Algebra — graded brackets, Jacobi, isomorphism, dimension
    §2b Boundary — degenerate 1+nc=0 locus, n=0/1 edge cases
    §2c Grading — the Z₃ grading: degrees, direct sum, bracket_graded
    §2d FullIsomorphism — every Jacobi-locus algebra ≅ sl(n+1)
    §3  Lattice — Z₃ closure, 17 directions, 44-vector shell cut
    §3b Generator — constructive rewrite generator, soundness, completeness
    §3c Bridge — dimNF(Hyb) = 24 refuted; 24 is algebraic, not lattice
    §3d IntermediateStates — the angular combinatorics of the intermediate states
    §4  Arithmetic — Cabibbo chain λ = 73/324, 19-dim failure
    §5  Physics — PMNS closed forms and octant sum rule
    §5b Assumptions — A1–A4 of Section 9 made explicit
    §5c Projection — the projection lemma (eq. 14) as a Parseval theorem
    §5d Isotropy — the isotropy theorem (eq. 15): εq² dilution and ⟨cos²θ⟩ = 1/2
    §5e Casimir — C₂(3) = 4/3 from the Gell-Mann matrices
    §5f Selection — why n = 4: four independent routes
    §5g TwoLoop — the two-loop test of the trace heuristic (negative result)
    §6/§8 No-go — CKM phase, dimensional scaling
-/
import Mathlib

import RIA24D.Arithmetic
import RIA24D.Algebra.Bracket
import RIA24D.Algebra.Jacobi
import RIA24D.Algebra.Isomorphism
import RIA24D.Algebra.Sufficiency
import RIA24D.Algebra.Boundary
import RIA24D.Algebra.Grading
import RIA24D.Algebra.FullIsomorphism
import RIA24D.Lattice.Closure
import RIA24D.Lattice.Generator
import RIA24D.Lattice.Bridge
import RIA24D.Lattice.IntermediateStates
import RIA24D.Physics.PMNS
import RIA24D.Physics.Projection
import RIA24D.Physics.Isotropy
import RIA24D.Physics.Casimir
import RIA24D.Physics.Selection
import RIA24D.Physics.TwoLoop
import RIA24D.Physics.Assumptions
import RIA24D.Physics.NoGo

namespace RIA24D

/-- The complete ledger of formalized results (all proved, no axioms). -/
def summary : String :=
  "RIA24D: Jacobi iff c(1+nα)=1−α for n≥2 (CharZero: 1+nc≠0 automatic); " ++
  "dim g = n²+2n (24 at n=4); n=0,1 Jacobi holds unconditionally; " ++
  "Z₃ grading: bracket_graded (deg d+e in ZMod 3), g_n = g0⊕g1⊕g2, skew-symmetry; " ++
  "every Jacobi-locus algebra ≅ sl(n+1) (traceShift bijective + blockMap); " ++
  "projection lemma (eq. 14) proved: Parseval Σᵢ⟪bᵢ,P bᵢ⟫ = dim range P, " ++
  "so εq = dim g₁/dim g = 4/24 = 1/6 for every orthonormal basis (no longer an assumption); " ++
  "u(3) dilution 1/9 from the same identity; " ++
  "isotropy theorem (eq. 15) proved: εq² = 1/36 is the Kronecker (second-order) dilution, " ++
  "⟨cos²θ⟩ = 1/2 is the maximally mixed weight, and 1/2 ⟺ half-dimensional " ++
  "(half_iff_halfdim), so δλ/λ₀ = 1/72 is a theorem (oneLoop_n4); " ++
  "C₂(3) = 4/3 derived: Σ_a T^a T^a = (4/3)·1 from the 8 Gell-Mann generators, " ++
  "matching (N²−1)/(2N) at N=3 (hC2 hypothesis removed); " ++
  "bridge dimNF(Hyb) = 24 refuted (actual count 18); 24 = dim g₄ is algebraic, " ++
  "n²+2n=24 ⟺ n=4, and no lattice family subset reaches 24; " ++
  "n = 4 selected by four routes: λ(n) strictly decreasing with λ(4) = 73/324 " ++
  "(n4_unique_of_lam), SM block embedding forces N ≥ 5 hence n ≥ 4 " ++
  "(sm_embedding_lower_bound, no_sm_embedding_su4), δλ/λ₀ = 1/(2(n+2)²) = 1/72 " ++
  "⟹ n = 4 (n_from_oneloop), and n²+2n = 24 ⟺ n = 4; " ++
  "algebra alone does not force n (n4_not_forced_by_algebra); " ++
  "intermediate-state combinatorics: all 12 lattice directions lie in the 2D plane " ++
  "dem-perp, so <cos^2> = 1/2 is plane geometry, axis-independent for every lattice " ++
  "axis (avgCos2_hybrid/root) — A3 discharged without a density matrix; " ++
  "two-loop readings enumerated exactly (1/2, 1/4, 3/8 giving lambda = 439/1944, " ++
  "877/3888, 65/288) and ALL make the fit worse (lam_ordering_all_readings); " ++
  "isotropy provably breaks at three loops (11/32 vs 9/32, axis-dependent); " ++
  "two-loop test of the trace heuristic: δ₂ = εq³⟨cos²θ⟩² = 1/864 is forced, " ++
  "δ₂ = δ₁/12 ≠ δ₁² (not geometric in the one-loop weight), and it makes the fit " ++
  "WORSE (λ₁ = 73/324 < λ₂ = 877/3888 < λ_∞ = 67/297); the heuristic is " ++
  "underdetermined at two loops (0 / 1/864 / 1/432 by angular combinatorics); " ++
  "λ = 73/324 derived from explicit A1–A2 + A3' (hA3/hproj/hC2 removed); " ++
  "sin²θ_W = 3/8 from the SU(5) normalization; " ++
  "17 directions saturate at level 2; 44-vector cut at 486; " ++
  "closure generator sound, complete and monotone (reachable ↔ inClosure); " ++
  "CKM phase and scale no-gos."

end RIA24D
