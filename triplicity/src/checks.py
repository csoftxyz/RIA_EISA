"""
================================================================================
 checks.py -- The eight verification checks behind every claim in the paper
================================================================================

DESIGN PRINCIPLE
----------------
Each check is a function returning a `Result` record.  A check never merely
prints "OK": it carries the actual computed objects (matrices, ranks, divisor
sets) so that the log file is evidence, not testimony.  A referee can read the
log and see the numbers, not just a verdict.

Every check is written to be FALSIFIABLE: it compares a computed quantity
against an independently stated expectation, and fails loudly on mismatch.
Several checks exist specifically because an earlier draft got them wrong; those
are marked REGRESSION.

CONTENTS
--------
  check_01  Homogeneity obstruction: rescaling closure, and the congruence class
  check_02  Rank 4 / nullity 1 with fixed hypercharges; N_g exactly free
  check_03  Cubic factorisation 18a(3a-b)(3a+b) on a 169-point grid
  check_04  Family-universality brute force as an independent cross-check
  check_05  Evans constants: provenance and the 2*3+2*2 != 6 regression
  check_06  Evans Table 1 reproduction and the uniqueness intersection
  check_07  Semidirect-product residue classes, with explicit convention switch
  check_08  Spinor condition uniqueness; sterile-neutrino nullity growth

USAGE
-----
    from checks import ALL_CHECKS
    for fn in ALL_CHECKS:
        result = fn()
        print(result.passed, result.summary)

Or simply run `python run_all.py`, which writes a full log.
================================================================================
"""

from fractions import Fraction

from exact import rank, nullspace, divisors, mat_vec, is_zero
from physics import (
    HYPERCHARGES, MULTIPLICITY_MATRIX, anomaly_conditions_fixed_charges,
    linear_basis, cubic_on_basis, cubic_factorised,
    evans_eq4, evans_eq9, gaugino_constant_su3, gaugino_constant_su2,
    dp_condition, spinor_condition,
)


# ==============================================================================
# Result container
# ==============================================================================

class Result:
    """Outcome of one check, carrying both a verdict and the underlying evidence.

    Attributes
    ----------
    name : str
        Short identifier, e.g. "check_02_rank_nullity".
    passed : bool
        True only if every assertion inside the check held.
    summary : str
        One-line human-readable verdict.
    details : list of str
        Line-by-line evidence: the actual numbers, matrices and sets computed.
        This is what makes the log auditable.
    """

    def __init__(self, name):
        self.name = name
        self.passed = True
        self.summary = ""
        self.details = []

    def log(self, line=""):
        """Append one evidence line."""
        self.details.append(str(line))

    def expect(self, condition, description):
        """Record an assertion; a failure flips `passed` but does not abort.

        We deliberately continue after a failure so that a single run reports
        ALL problems rather than only the first one.
        """
        ok = bool(condition)
        self.passed = self.passed and ok
        self.log(("  [PASS] " if ok else "  [FAIL] ") + description)
        return ok

    def finish(self, summary):
        self.summary = summary
        return self


# ==============================================================================
# check_01 -- The obstruction itself
# ==============================================================================

def check_01_homogeneity():
    """Verify the two halves of the homogeneity obstruction.

    CLAIM UNDER TEST
    ----------------
    (a) If conditions are A n = 0 (mod m), the admissible set is closed under
        n -> k n.  Consequently no unique or bounded N_g is selected.
    (b) The 6d condition is of exactly this form, so it yields a congruence
        class {3, 6, 9, ...}, and 'three' comes from minimality, not the anomaly.

    METHOD
    ------
    For (a) we take the actual SM multiplicity matrix and verify rescaling
    closure on the diagonal ray for k up to 10^6 -- an exact integer test.
    For (b) we enumerate n_g up to 24 and check the pattern is exactly the
    multiples of 3, then verify closure under multiplication directly.
    """
    r = Result("check_01_homogeneity_obstruction")
    M = MULTIPLICITY_MATRIX

    r.log("Part (a): rescaling closure of the fixed-charge system")
    r.log("  matrix M (rows = SU3^2U1, SU2^2U1, gravitational, U1^3):")
    for row in M:
        r.log("    " + str(row))

    # The diagonal ray is the claimed kernel; test k from 1 to 12 and two large k.
    test_ks = list(range(1, 13)) + [10**3, 10**6]
    all_ok = True
    for k in test_ks:
        vec = [k] * 5                      # (k,k,k,k,k)
        image = mat_vec(M, vec)            # exact M @ v
        ok = is_zero(image)
        all_ok = all_ok and ok
        if k <= 4 or k >= 10**3:           # log a representative subset
            r.log(f"    k={k:>8}: M@(k,k,k,k,k) = {[str(x) for x in image]}  zero={ok}")
    r.expect(all_ok, "every rescaled diagonal vector is annihilated exactly")

    r.log("")
    r.log("Part (b): the 6d global anomaly condition is homogeneous")
    admissible = [n for n in range(1, 25) if dp_condition(n, n_c=3)]
    r.log(f"  n_g in 1..24 satisfying n_g*(3+1) = 0 mod 6: {admissible}")
    r.expect(admissible == [3, 6, 9, 12, 15, 18, 21, 24],
             "admissible set is exactly the multiples of 3 (a congruence class)")

    # Direct closure test: if n works, k*n must work for every k.
    closure = all(dp_condition(3 * k, n_c=3) for k in range(1, 40))
    r.expect(closure, "closed under n_g -> k*n_g for k = 1..39")

    r.log("")
    r.log("  CONSEQUENCE: the anomaly alone cannot select 3 over 6 or 9.")
    r.log("  Selecting three requires minimality + perturbativity (separate inputs).")

    return r.finish("homogeneity obstruction verified; 6d gives a class, not a number")


# ==============================================================================
# check_02 -- Rank and kernel: N_g is exactly free
# ==============================================================================

def check_02_rank_nullity():
    """Establish rank(M) = 4, nullity 1, kernel = diagonal ray.

    THIS IS THE PAPER'S COROLLARY 1.
    --------------------------------
    With hypercharges FIXED, all four anomaly conditions are linear homogeneous
    in the five multiplicities.  If rank = 4 then the kernel is one-dimensional;
    if that kernel is spanned by (1,1,1,1,1) then:
        * unequal multiplicities are EXCLUDED (family universality is exact);
        * the common value k is UNCONSTRAINED (N_g is free).

    Both halves matter.  Universality alone would be a weak statement; it is the
    freedom of k that constitutes the obstruction.

    METHOD
    ------
    Exact Gaussian elimination over Q (see exact.py).  Then verify the returned
    kernel vector by direct multiplication, and confirm the nullity by the
    rank-nullity theorem.
    """
    r = Result("check_02_rank_and_kernel")
    M = anomaly_conditions_fixed_charges()

    r.log("Coefficient matrix with hypercharges fixed to (1,-4,2,-3,6)/6:")
    for row in M:
        r.log("    " + str(row))

    rk = rank(M)
    n_unknowns = 5
    nullity = n_unknowns - rk
    r.log("")
    r.log(f"  exact rank      = {rk}")
    r.log(f"  unknowns        = {n_unknowns}")
    r.log(f"  nullity = 5 - r = {nullity}")
    r.expect(rk == 4, "rank is exactly 4")
    r.expect(nullity == 1, "nullity is exactly 1 (rank-nullity theorem)")

    ker = nullspace(M)
    r.log("")
    r.log(f"  integer kernel basis: {ker}")
    r.expect(len(ker) == 1, "kernel basis has exactly one vector")

    if ker:
        v = ker[0]
        # Normalise sign/scale for comparison: the ray, not a specific multiple.
        primitive = v
        r.expect(all(x == primitive[0] for x in primitive),
                 "kernel vector is the diagonal ray (all entries equal)")
        # Independent verification by direct multiplication.
        image = mat_vec(M, v)
        r.expect(is_zero(image), f"M @ {v} = 0 verified by direct multiplication")

    r.log("")
    r.log("  INTERPRETATION")
    r.log("    - unequal multiplicities are forbidden (universality is EXACT)")
    r.log("    - the common multiplicity k is FREE for every integer k >= 0")
    r.log("    - therefore N_g is not determined, and no enumeration is needed")

    return r.finish("rank 4, nullity 1, kernel = diagonal ray: N_g exactly free")


# ==============================================================================
# check_03 -- Cubic factorisation (Regime A)
# ==============================================================================

def check_03_cubic_factorisation():
    """Verify A_3 = 18a(3a-b)(3a+b) on a 169-point integer grid.

    WHY A GRID RATHER THAN SYMBOLIC ALGEBRA
    --------------------------------------
    Both sides are polynomials of total degree 3 in (a,b).  Two such polynomials
    agreeing on a sufficiently large grid are identical.  A 13x13 grid is far
    more than enough to pin down a degree-3 bivariate polynomial, and it needs
    no symbolic engine -- keeping the repository dependency-free.

    REGRESSION NOTE
    ---------------
    An earlier draft quoted -(1/3) c1 (3c0-c1)(3c0+2c1).  That form is NOT
    symmetric under b -> -b, whereas the u <-> d relabelling symmetry demands
    that it be.  This check therefore tests BOTH numerical agreement AND the
    symmetry, so an asymmetric replacement cannot pass.
    """
    r = Result("check_03_cubic_factorisation")

    r.log("Basis of the linear solution space (hypercharges unknown):")
    r.log("    (y_Q,y_u,y_d,y_L,y_e) = (a, -a+b, -a-b, -3a, 6a)   [HYPERCHARGES]")
    r.log("")
    r.log("Comparing direct evaluation against 18*a*(3a-b)*(3a+b)")
    r.log("on the grid a,b in [-6,6]  (13 x 13 = 169 points):")

    mismatches = []
    for a in range(-6, 7):
        for b in range(-6, 7):
            direct = cubic_on_basis(a, b)
            claimed = cubic_factorised(a, b)
            if direct != claimed:
                mismatches.append((a, b, direct, claimed))

    r.log(f"  points tested : 169")
    r.log(f"  mismatches    : {len(mismatches)}")
    if mismatches:
        for m in mismatches[:5]:
            r.log(f"    a={m[0]} b={m[1]} direct={m[2]} claimed={m[3]}")
    r.expect(not mismatches, "closed form agrees with direct evaluation everywhere")

    # Symmetry test: b -> -b must leave A_3 invariant (u <-> d relabelling).
    asym = [(a, b) for a in range(-6, 7) for b in range(-6, 7)
            if cubic_factorised(a, b) != cubic_factorised(a, -b)]
    r.expect(not asym, "factorisation is symmetric under b -> -b (u <-> d)")

    # Identify the three roots explicitly.
    r.log("")
    r.log("  The three linear factors and their rays:")
    r.log(f"    a=0, b=1   -> {linear_basis(0, 1)}   vector-like direction")
    r.log(f"    a=1, b=-3  -> {linear_basis(1, -3)}   chiral ray #1")
    r.log(f"    a=1, b=+3  -> {linear_basis(1, 3)}   chiral ray #2")
    r.expect(linear_basis(1, -3) == (1, -4, 2, -3, 6), "ray #1 is (1,-4,2,-3,6)")
    r.expect(linear_basis(1, 3) == (1, 2, -4, -3, 6), "ray #2 is (1,2,-4,-3,6)")

    # The two rays must be exchanged by swapping the u and d slots.
    ray1, ray2 = linear_basis(1, -3), linear_basis(1, 3)
    swapped = (ray1[0], ray1[2], ray1[1], ray1[3], ray1[4])
    r.expect(swapped == ray2, "u <-> d exchange maps ray #1 to ray #2")

    return r.finish("18a(3a-b)(3a+b) exact on 169 points; symmetry and rays confirmed")


# ==============================================================================
# check_04 -- Brute-force cross-check of universality
# ==============================================================================

def check_04_universality_bruteforce():
    """Independent brute-force confirmation of family universality.

    STATUS OF THIS CHECK
    --------------------
    This is a CROSS-CHECK, not the proof.  The proof is the rank argument in
    check_02, which holds for every k with no upper bound.  An earlier draft
    presented a 0..6 scan as if it were the evidence and then apologised that
    "the range 6 is a scan bound, not a theorem".  That framing was wrong: the
    statement IS a theorem.  The scan is retained only as an independent
    implementation check, and additionally we test very large k.

    METHOD
    ------
    Enumerate all 7^5 = 16807 multiplicity tuples in {0..6}^5, apply all four
    conditions with the physical hypercharges, and collect the solutions.
    """
    r = Result("check_04_universality_crosscheck")
    M = MULTIPLICITY_MATRIX

    r.log("Exhaustive scan of (n_Q,n_u,n_d,n_L,n_e) in {0,...,6}^5")
    r.log("  total tuples: 7^5 = 16807")

    # Manual nested loops avoid itertools import and make the enumeration explicit.
    solutions = []
    count = 0
    for nQ in range(7):
        for nu in range(7):
            for nd in range(7):
                for nL in range(7):
                    for ne in range(7):
                        count += 1
                        v = (nQ, nu, nd, nL, ne)
                        if is_zero(mat_vec(M, v)):
                            solutions.append(v)

    r.log(f"  tuples examined: {count}")
    r.log(f"  solutions found: {solutions}")
    expected = [(k, k, k, k, k) for k in range(7)]
    r.expect(solutions == expected, "solutions are exactly the seven diagonal tuples")
    r.expect(all(len(set(v)) == 1 for v in solutions), "every solution is diagonal")

    r.log("")
    r.log("Large-k test (beyond any scan range), confirming the theorem has no bound:")
    for k in (10, 100, 10**4, 10**6, 10**9):
        ok = is_zero(mat_vec(M, [k] * 5))
        r.log(f"    k = {k:>12}: annihilated = {ok}")
        r.expect(ok, f"diagonal tuple with k={k} is admissible")

    return r.finish("brute force agrees with rank argument; diagonal valid for all k")


# ==============================================================================
# check_05 -- Evans constants: provenance + arithmetic regression
# ==============================================================================

def check_05_evans_constants():
    """Pin down where the constant in Evans Eq. (4) comes from.

    REGRESSION (this check exists because of a real error)
    -----------------------------------------------------
    An earlier draft said the 6 was "2T(adj) summed over the SU(3) and SU(2)
    gauginos: 2*3 + 2*2 = 6".  Two things are wrong with that:
        (i)  arithmetic: 2*3 + 2*2 = 10, not 6;
        (ii) provenance: the two constants live in two DIFFERENT equations and
             are never added.
    This check asserts the correct arithmetic AND replays the elimination that
    shows the surviving 6 is the SU(3) constant alone.

    THE ELIMINATION, REPLAYED SYMBOLICALLY IN INTEGERS
    --------------------------------------------------
    With X = 3 r10 + r5 - 4:
        Eq(1): 6 + n_g X = 0
        Eq(2): 4 + n_g X + (r_u + r_d - 2) = 0
    Yukawa: r_u = 2 - 2 r10,  r_d = 2 - r10 - r5  =>  r_u + r_d = 4 - 3 r10 - r5.
    Eq(5): r_u + r_d = 4  =>  3 r10 + r5 = 0  =>  X = -4.
    Substitute into Eq(1): 6 - 4 n_g = 0.
    """
    r = Result("check_05_evans_constant_provenance")

    c3 = gaugino_constant_su3()
    c2 = gaugino_constant_su2()
    r.log("Gaugino anomaly constants, 2*T(adj) with T(adj)=N for SU(N):")
    r.log(f"  SU(3)_c : 2*3 = {c3}   <- appears in Evans Eq. (1), survives into Eq. (4)")
    r.log(f"  SU(2)_L : 2*2 = {c2}   <- appears in Evans Eq. (2), a SEPARATE equation")
    r.expect(c3 == 6, "SU(3) constant is 6")
    r.expect(c2 == 4, "SU(2) constant is 4")

    r.log("")
    r.log("REGRESSION: the two constants are NOT added.")
    r.log(f"  2*3 + 2*2 = {c3 + c2}   (this is 10, and is NOT the constant in Eq. (4))")
    r.expect(c3 + c2 == 10, "2*3+2*2 = 10 (guards against the earlier '=6' error)")
    r.expect(c3 + c2 != c3, "the sum differs from the Eq.(4) constant, so 'summed' is wrong")

    r.log("")
    r.log("Replaying the elimination symbolically, then evaluating it.")
    # Step 1: derive r_u + r_d from the Yukawa relations, as integers in r10, r5.
    #   r_u = 2 - 2 r10   and   r_d = 2 - r10 - r5
    # so r_u + r_d = 4 - 3 r10 - r5.  We verify this identity on a grid rather
    # than stating it, so the algebra is checked, not asserted.
    ident_ok = True
    for r10 in range(-4, 5):
        for r5 in range(-4, 5):
            r_u = 2 - 2 * r10
            r_d = 2 - r10 - r5
            ident_ok = ident_ok and (r_u + r_d == 4 - 3 * r10 - r5)
    r.expect(ident_ok, "Yukawa identity r_u+r_d = 4-3r10-r5 holds on a 9x9 grid")

    # Step 2: Eq.(5) imposes r_u + r_d = 4.  Substituting the identity gives
    #   4 - (3r10 + r5) = 4,
    # and we SOLVE this linear equation for the combination S = 3r10 + r5
    # by exact rational arithmetic, rather than writing down the answer.
    from exact import solve_linear   # local import keeps the module list tidy
    target = 4                       # the value Eq.(5) demands for r_u + r_d
    # identity: r_u + r_d = 4 - S, so the equation to solve is 4 - S = target.
    combo = solve_linear(-1, 4 - target)   # -S = target - 4  =>  S = 4 - target
    r.log(f"  Eq.(5): r_u+r_d = {target}; identity r_u+r_d = 4 - S")
    r.log(f"  solving 4 - S = {target} gives S = 3r10+r5 = {combo}")
    r.expect(combo == 0, "Eq.(5) + Yukawa force 3r10+r5 = 0 (solved, not assumed)")

    # Step 3: X = 3r10 + r5 - 4, now COMPUTED from the solved combination.
    X_forced = combo - 4
    r.log(f"  X = (3r10+r5) - 4 = {combo} - 4 = {X_forced}")
    r.expect(X_forced == -4, "X = -4 follows from the solved combination")

    # Cross-check against the explicit charges of Evans Table 2 (Z_6R model),
    # where r_10 = -1, r_5 = 3 satisfy 3r10+r5 = 0 exactly.
    r10_t2, r5_t2 = -1, 3
    X_t2 = 3 * r10_t2 + r5_t2 - 4
    r.log(f"  cross-check with Table 2 charges r_10={r10_t2}, r_5={r5_t2}: "
          f"3r10+r5 = {3*r10_t2+r5_t2}, X = {X_t2}")
    r.expect(3 * r10_t2 + r5_t2 == combo, "Table 2 charges satisfy the constraint")
    r.expect(X_t2 == X_forced, "Table 2 charges give the same X")

    r.log("")
    r.log("  Substituting X = -4 into Eq.(1): 6 + n_g*(-4) = 6 - 4 n_g")
    for ng in (1, 2, 3, 4, 5):
        lhs = c3 + ng * X_forced
        r.log(f"    n_g={ng}: 6 + {ng}*(-4) = {lhs:>4}   evans_eq4 = {evans_eq4(ng):>4}")
        r.expect(lhs == evans_eq4(ng), f"Eq.(4) at n_g={ng} matches the elimination")

    r.log("")
    r.log("  Eq.(9) is also inhomogeneous: 2(-10 n_g + 3) = -20 n_g + 6")
    for ng in (3, 4, 5):
        r.log(f"    n_g={ng}: evans_eq9 = {evans_eq9(ng)}, -20*{ng}+6 = {-20*ng+6}")
        r.expect(evans_eq9(ng) == -20 * ng + 6, f"Eq.(9) expands correctly at n_g={ng}")

    return r.finish("constant 6 is SU(3) gaugino alone; 2*3+2*2=10 regression guarded")


# ==============================================================================
# check_06 -- Evans Table 1 and the uniqueness intersection
# ==============================================================================

def check_06_evans_table_and_uniqueness():
    """Reproduce Evans Table 1 exactly, then establish uniqueness of three.

    LOGIC OF THE UNIQUENESS ARGUMENT
    --------------------------------
    A congruence C = 0 (mod N) holds iff N divides C.  So:
        admissible orders from Eq.(4) = divisors(6 - 4 n_g)
        admissible orders from Eq.(9) = divisors(2(-10 n_g + 3))
    Requiring BOTH means intersecting the two divisor sets.

    A Z_2 is NOT an R-symmetry (after a Lorentz rotation it becomes an ordinary
    Z_2), so only N > 2 counts.  We find:
        n_g = 1, 2 : no N > 2 at all  -> excluded
        n_g = 3    : N in {6, 3}      -> allowed
        n_g = 4    : only {2, 1}      -> no R-symmetry -> excluded
        n_g = 5    : only {2, 1}      -> no R-symmetry -> excluded
    With n_g >= 6 excluded by a Landau pole (a separate physical input, taken
    from the source), three is unique.

    SCOPE LIMIT
    -----------
    Eq.(9) requires a semi-simple embedding.  For product-group unification it
    is unavailable and n_g = 3, 4, 5 all survive.  This check reports both
    situations so the limitation is visible in the log.
    """
    r = Result("check_06_evans_table1_and_uniqueness")

    # Published Table 1 of arXiv:1111.2481, transcribed for comparison.
    published = {1: [2, 1], 2: [2, 1], 3: [6, 3, 2, 1],
                 4: [10, 5, 2, 1], 5: [14, 7, 2, 1]}

    r.log("STEP 1 -- reproduce Evans Table 1 from Eq.(4): 6 - 4 n_g = 0 mod N")
    r.log("  n_g | 6-4n_g | admissible N (divisors)      | published Table 1")
    r.log("  ----+--------+----------------------------+------------------")
    computed4 = {}
    for ng in range(1, 6):
        c = evans_eq4(ng)
        ds = divisors(c)
        computed4[ng] = ds
        r.log(f"   {ng}  | {c:>6} | {str(ds):<26} | {published[ng]}")
        r.expect(ds == published[ng], f"Table 1 row n_g={ng} reproduced exactly")

    r.log("")
    r.log("STEP 2 -- Eq.(4) ALONE does not give uniqueness")
    for ng in range(1, 6):
        r_orders = [N for N in computed4[ng] if N > 2]
        r.log(f"  n_g={ng}: R-symmetries (N>2) from Eq.(4) alone = {r_orders}")
    r.expect([N for N in computed4[3] if N > 2] != [], "n_g=3 allowed by Eq.(4)")
    r.expect([N for N in computed4[4] if N > 2] != [], "n_g=4 ALSO allowed by Eq.(4)")
    r.expect([N for N in computed4[5] if N > 2] != [], "n_g=5 ALSO allowed by Eq.(4)")
    r.log("  => Eq.(4) alone only excludes n_g = 1, 2. Uniqueness needs Eq.(9).")

    r.log("")
    r.log("STEP 3 -- add Eq.(9): 2(-10 n_g + 3) = 0 mod N, then intersect")
    r.log("  n_g | Eq.(9) value | divisors of Eq.(9)                  | intersection")
    r.log("  ----+--------------+-------------------------------------+-------------")
    for ng in (3, 4, 5):
        c9 = evans_eq9(ng)
        ds9 = divisors(c9)
        inter = sorted(set(computed4[ng]) & set(ds9), reverse=True)
        r.log(f"   {ng}  | {c9:>12} | {str(ds9):<35} | {inter}")
        r_orders = [N for N in inter if N > 2]
        r.log(f"        R-symmetries surviving (N>2): {r_orders}")
        if ng == 3:
            r.expect(r_orders == [6, 3], "n_g=3 retains N=6 and N=3")
        else:
            r.expect(r_orders == [], f"n_g={ng} retains NO R-symmetry of order > 2")

    r.log("")
    r.log("STEP 4 -- scope limit: product-group (non-semi-simple) unification")
    r.log("  Eq.(9) is unavailable, so only Eq.(4) applies and n_g=3,4,5 all survive.")
    r.log("  Uniqueness of three is therefore CONDITIONAL on a semi-simple embedding.")
    r.log("  n_g >= 6 is excluded by a Landau pole (input from the source, not computed).")

    return r.finish("Evans Table 1 reproduced exactly; three unique only with Eq.(9)")


# ==============================================================================
# check_07 -- Semidirect-product residue classes (convention regression)
# ==============================================================================

def check_07_residue_classes():
    """Check the hypercharge residue classes, with the convention made explicit.

    REGRESSION
    ----------
    An earlier review claimed the source's residue set {0,1,3,4} was wrong,
    based on computing -1/3 mod 1 as 2/6.  That is an arithmetic error:
        -1/3 = -2/6 = +4/6 (mod 1)   ->  n = 4, not 2.
    The source quotes {0,1,3,4} in the RIGHT-HANDED convention where
    Q_em = I_3 + Y and the SM fields carry Y = (1/6, 2/3, -1/3, -1/2, -1).
    In that convention the set IS {0,1,3,4} and the source is correct.

    In the ALL-LEFT-HANDED convention used elsewhere in this repository the
    conjugate fields carry opposite hypercharge and the set becomes {0,1,2,3}.
    Both are right; they are different conventions.  This check computes both
    and asserts each, so the distinction cannot be lost again.
    """
    r = Result("check_07_hypercharge_residue_classes")

    def residue_n(y):
        """n such that Y = n/6 modulo integers, returned in {0,...,5}."""
        return int((Fraction(y) * 6) % 6)

    r.log("First, the arithmetic that was previously got wrong:")
    val = Fraction(-1, 3) % 1
    r.log(f"  -1/3 mod 1 = {val}   ->  n = {residue_n(Fraction(-1,3))}")
    r.expect(val == Fraction(2, 3), "-1/3 mod 1 equals 2/3 (= 4/6), NOT 2/6")
    r.expect(residue_n(Fraction(-1, 3)) == 4, "residue index of -1/3 is n=4")

    r.log("")
    r.log("RIGHT-HANDED convention (as in Hattori et al., Q_em = I_3 + Y):")
    rh = [("q_L", Fraction(1, 6)), ("u_R", Fraction(2, 3)),
          ("d_R", Fraction(-1, 3)), ("l_L", Fraction(-1, 2)),
          ("e_R", Fraction(-1)), ("Phi", Fraction(1, 2))]
    rh_set = set()
    for label, y in rh:
        n = residue_n(y)
        rh_set.add(n)
        r.log(f"    {label:<4} Y = {str(y):>5}  ->  n = {n}")
    r.log(f"  residue set = {sorted(rh_set)}")
    r.expect(sorted(rh_set) == [0, 1, 3, 4],
             "right-handed convention gives exactly {0,1,3,4} (source is CORRECT)")

    r.log("")
    r.log("ALL-LEFT-HANDED convention (used elsewhere in this repository):")
    lh = [("Q", Fraction(1, 6)), ("u^c", Fraction(-2, 3)),
          ("d^c", Fraction(1, 3)), ("L", Fraction(-1, 2)),
          ("e^c", Fraction(1))]
    lh_set = set()
    for label, y in lh:
        n = residue_n(y)
        lh_set.add(n)
        r.log(f"    {label:<4} Y = {str(y):>5}  ->  n = {n}")
    r.log(f"  residue set = {sorted(lh_set)}")
    r.expect(sorted(lh_set) == [0, 1, 2, 3],
             "left-handed convention gives {0,1,2,3} (a different, also valid, set)")

    r.log("")
    r.log("  CONCLUSION: the two sets differ ONLY by convention. Neither is an error.")
    r.log("  The representation-dependent rule Y = r2/2 - r3/3 (mod Z) is the")
    r.log("  convention-independent statement, and is what the manuscript quotes.")

    return r.finish("residue sets {0,1,3,4} (RH) and {0,1,2,3} (LH) both verified")


# ==============================================================================
# check_08 -- Spinor uniqueness and the sterile-neutrino direction
# ==============================================================================

def check_08_spinor_and_sterile():
    """Two short checks on the remaining routes.

    (a) SPINOR CONDITION.  4(n_c+1) = 2^(n_c+1) has the unique solution n_c = 3
        in a generous search range.  Both sides then equal 16, the dimension of
        the SO(10) chiral spinor.  Note this constrains n_c, NOT n_g.

    (b) STERILE NEUTRINOS.  Appending n_nu copies of a Y = 0 singlet adds a ZERO
        COLUMN to the multiplicity matrix.  A zero column cannot raise the rank,
        so the rank stays 4 while the number of unknowns rises to 6: the nullity
        grows to 2.  The sterile count is therefore a FREE direction.

        This is a LINEAR-ALGEBRA ANALOGUE of the freedom that topological
        constructions exploit when they replace missing sterile neutrinos by a
        topological sector.  It is NOT a reproduction of that argument, which
        concerns discrete (B+L) gauge-gravitational anomalies classified by
        five-dimensional spin bordism.  We state the analogy and no more.
    """
    r = Result("check_08_spinor_and_sterile_direction")

    r.log("Part (a): spinor counting condition 4(n_c+1) = 2^(n_c+1)")
    sols = []
    for nc in range(0, 13):
        lhs, rhs = 4 * (nc + 1), 2 ** (nc + 1)
        if lhs == rhs:
            sols.append(nc)
            r.log(f"    n_c={nc}: 4*{nc+1} = {lhs}, 2^{nc+1} = {rhs}  <-- SOLUTION")
    r.log(f"  solutions in n_c = 0..12: {sols}")
    r.expect(sols == [3], "unique solution is n_c = 3")
    r.expect(4 * (3 + 1) == 16 and 2 ** (3 + 1) == 16, "both sides equal 16 at n_c=3")
    r.log("  NOTE: this fixes n_c. It says nothing about n_g.")

    r.log("")
    r.log("Part (b): appending a hypercharge-neutral sterile singlet")
    M = anomaly_conditions_fixed_charges()
    r.log(f"  5-multiplet system: rank = {rank(M)}, unknowns = 5, nullity = {5 - rank(M)}")

    # A Y=0 field contributes 0 to every anomaly: its column is identically zero.
    M6 = [row + [0] for row in M]
    r.log("  matrix with the sterile column appended (all zeros):")
    for row in M6:
        r.log("    " + str(row))
    rk6 = rank(M6)
    r.log(f"  6-multiplet system: rank = {rk6}, unknowns = 6, nullity = {6 - rk6}")
    r.expect(rk6 == 4, "rank unchanged at 4 (a zero column cannot add rank)")
    r.expect(6 - rk6 == 2, "nullity grows to 2: the sterile count is a free direction")

    ker6 = nullspace(M6)
    r.log(f"  integer kernel basis: {ker6}")
    r.expect(len(ker6) == 2, "kernel basis has two vectors")

    r.log("")
    r.log("  This is a linear-algebra ANALOGUE of the topological replacement of")
    r.log("  missing sterile neutrinos, not a reproduction of the bordism argument.")

    return r.finish("spinor fixes n_c=3 uniquely; sterile singlet raises nullity to 2")


# ==============================================================================
# check_09 -- The two regimes must not be conflated (REGRESSION)
# ==============================================================================

def check_09_regime_separation():
    """Guard the distinction that an earlier draft got wrong.

    REGRESSION
    ----------
    The parametrisation (a, -a+b, -a-b, -3a, 6a) was once written as
    (n_Q, n_u, n_d, n_L, n_e), i.e. as MULTIPLICITIES.  It is not: it
    parametrises the HYPERCHARGE integers y = 6Y in Regime A.  At a=1, b=-3a
    it returns (1,-4,2,-3,6), the SM hypercharges; for generic (a,b) it has
    negative entries, which no multiplicity can have.

    A second error in the same passage claimed that adding a hypercharge-carrying
    singlet raises the solution space to THREE dimensions.  In Regime B the rank
    saturates at four (the number of rows), so the nullity is two.  Three is the
    Regime A answer, where the unknowns are six charges and the rank is three.

    This check asserts both facts so neither confusion can return.
    """
    r = Result("check_09_regime_separation")

    r.log("Regime A: unknowns are HYPERCHARGES, multiplicities all equal one.")
    A_lin = [[2, 1, 1, 0, 0], [3, 0, 0, 1, 0], [6, 3, 3, 2, 1]]
    rA = rank(A_lin)
    r.log(f"  3 linear conditions on 5 charge unknowns: rank={rA}, nullity={5-rA}")
    r.expect(rA == 3, "Regime A linear rank is 3 (two-dimensional charge space)")

    # The basis really does solve the charge system.
    ok = all(sum(c*x for c, x in zip(row, linear_basis(a, b))) == 0
             for a in range(-5, 6) for b in range(-5, 6) for row in A_lin)
    r.expect(ok, "(a,-a+b,-a-b,-3a,6a) solves the CHARGE system on an 11x11 grid")
    r.expect(linear_basis(1, -3) == (1, -4, 2, -3, 6),
             "a=1,b=-3a reproduces 6Y of the SM -> these are hypercharges")
    neg = [linear_basis(a, b) for a in range(-3, 4) for b in range(-3, 4)
           if any(v < 0 for v in linear_basis(a, b))]
    r.expect(len(neg) > 0,
             "generic (a,b) gives negative entries -> cannot be multiplicities")

    r.log("")
    r.log("Regime A + one hypercharge-carrying singlet (6 charge unknowns):")
    A6 = [row + [0] for row in A_lin]
    A6[2][5] = 1                      # gravitational row picks up y_nu
    rA6 = rank(A6)
    r.log(f"  rank={rA6}, unknowns=6, nullity={6-rA6}")
    r.expect(6 - rA6 == 3, "Regime A with a charged singlet has nullity THREE")

    r.log("")
    r.log("Regime B: unknowns are MULTIPLICITIES, hypercharges fixed.")
    M = anomaly_conditions_fixed_charges()
    rM = rank(M)
    n_rows = len(M)
    r.log(f"  rank={rM}, rows={n_rows}, unknowns=5, nullity={5-rM}")

    # THE ARGUMENT IS AN IDENTITY, NOT A SAMPLE.
    # Appending a column cannot create a new row, so any extension has
    # rank <= n_rows = 4.  The original block already has rank 4, and adding
    # columns never lowers rank, so the extension has rank EXACTLY 4 for every
    # possible new column.  With 6 unknowns the nullity is 6 - 4 = 2 always.
    r.expect(rM == n_rows == 4,
             "rank already equals the row count, so it is saturated")
    r.log("  IDENTITY: rank(extension) <= #rows = 4, and rank >= rank(M) = 4,")
    r.log("            hence rank = 4 and nullity = 6 - 4 = 2 for ANY new column.")
    r.expect(6 - n_rows == 2, "nullity is 2 by rank-nullity, for every singlet charge")

    # The loop below merely ILLUSTRATES the identity; it is not the evidence.
    r.log("  Illustration (not the proof) for a few singlet charges:")
    for ynu in (0, 1, -1, 2, 6):
        My = [row + [c] for row, c in zip(M, (0, 0, ynu, ynu**3))]
        r.log(f"    y_nu={ynu:>2}: rank={rank(My)}, nullity={6-rank(My)}")

    r.log("")
    r.log("  The 'three dimensions' statement belongs to Regime A only.")
    return r.finish("regimes separated; Regime B nullity 2 is an identity, not a sample")


# ==============================================================================
# Registry
# ==============================================================================

ALL_CHECKS = [
    check_01_homogeneity,
    check_02_rank_nullity,
    check_03_cubic_factorisation,
    check_04_universality_bruteforce,
    check_05_evans_constants,
    check_06_evans_table_and_uniqueness,
    check_07_residue_classes,
    check_08_spinor_and_sterile,
    check_09_regime_separation,
]
