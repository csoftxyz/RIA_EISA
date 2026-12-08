"""
================================================================================
 physics.py -- Physical input: anomaly conditions and symmetry equations
================================================================================

WHAT THIS MODULE CONTAINS
-------------------------
Nothing here computes anything clever.  This module is the *dictionary* between
the physics literature and the integer matrices that `exact.py` manipulates.
Every number is transcribed from a cited equation, and every transcription is
annotated with its source so that a referee can check it against the paper.

Keeping the physics input separate from the linear algebra has a practical
benefit: if a referee disputes a coefficient, the dispute is localised to a
single documented line here, not spread through an algorithm.

CONVENTIONS (read this before checking any number)
--------------------------------------------------
1. ALL-LEFT-HANDED Weyl basis.  A right-handed field psi_R of hypercharge Y is
   replaced by its charge conjugate (psi_R)^c, which is left-handed with
   hypercharge -Y.  This is the standard way to write anomaly sums, because then
   every field contributes with the SAME sign and the anomaly is a plain sum.

2. Hypercharges in units of 1/6.  We store the INTEGER n where Y = n/6.  This
   keeps every matrix entry an integer and avoids rational bookkeeping.

3. Field ordering is fixed once and for all:

       index:      0     1     2     3     4
       field:      Q    u^c   d^c    L    e^c
       Y (x6):     1    -4     2    -3     6
       Y:         1/6  -2/3   1/3  -1/2    1
       d3:         3     3     3     1     1
       d2:         2     1     1     2     1
       d3*d2:      6     3     3     2     1

   Sanity check against the SM: Q is a colour triplet weak doublet (d3*d2 = 6);
   u^c and d^c are colour (anti)triplet weak singlets (3 each); L is a colour
   singlet weak doublet (2); e^c is a singlet (1).

   NOTE the sign pattern: u^c has Y = -2/3 (not +2/3) and d^c has Y = +1/3
   (not -1/3) precisely because of convention 1.  Mixing conventions here is the
   single easiest way to get a wrong answer, and it is why the residue-class
   check in check_07 is written with an explicit convention switch.

THE TWO REGIMES -- DO NOT CONFUSE THEM
--------------------------------------
The four anomaly conditions can be read in two different ways, and the paper's
whole argument depends on distinguishing them:

  REGIME A (hypercharges UNKNOWN, multiplicities = 1):
      Three conditions are linear in the Y's, one is CUBIC in the Y's.
      The cubic is what quantises hypercharge.  -> check_03, cubic factorisation.

  REGIME B (hypercharges FIXED to physical values, multiplicities UNKNOWN):
      Now Y_i and Y_i^3 are just NUMBERS, so all four conditions are LINEAR and
      HOMOGENEOUS in the multiplicities.  -> check_02, rank 4, N_g free.

Same four equations, two completely different mathematical characters.  The
obstruction theorem lives in Regime B.

REFERENCES
----------
[Evans]  J. L. Evans, M. Ibe, J. Kehayias, T. T. Yanagida,
         "Non-anomalous discrete R-symmetry decrees three generations",
         Phys. Rev. Lett. 109 (2012) 181801, arXiv:1111.2481.
         We use Eqs. (1), (2), (3), (4), (5), (9) and Table 1.
[DP]     B. A. Dobrescu, E. Poppitz,
         "Number of fermion generations derived from anomaly cancellation",
         Phys. Rev. Lett. 87 (2001) 031801, arXiv:hep-ph/0102010.
[Shrock96] R. Shrock, "Implications of anomaly constraints in the N_c-extended
         standard model", Phys. Rev. D 53 (1996) 6465.
[Shrock07] R. Shrock, "Constraints on N_c in extensions of the standard model",
         Phys. Rev. D 76 (2007) 055010, arXiv:0704.3464.
================================================================================
"""

__all__ = [
    "HYPERCHARGES", "D3", "D2", "WEIGHTS", "MULTIPLICITY_MATRIX",
    "anomaly_conditions_fixed_charges", "linear_basis",
    "cubic_on_basis", "cubic_factorised",
    "evans_eq4", "evans_eq9", "gaugino_constant_su3", "gaugino_constant_su2",
    "dp_condition", "spinor_condition",
]


# ==============================================================================
# SECTION 1 -- Standard Model input (Regime B coefficients)
# ==============================================================================

# Hypercharge integers n with Y = n/6, all-left-handed, ordered (Q,u^c,d^c,L,e^c).
# These are the physical SM values; nothing is fitted or assumed beyond them.
HYPERCHARGES = (1, -4, 2, -3, 6)

# Colour dimension of each multiplet: triplet, triplet, triplet, singlet, singlet.
D3 = (3, 3, 3, 1, 1)

# Weak-isospin dimension: doublet, singlet, singlet, doublet, singlet.
D2 = (2, 1, 1, 2, 1)

# The multiplicity weight d3*d2 that multiplies each field in an anomaly sum.
# Computed rather than hard-coded so that a change to D3/D2 propagates.
WEIGHTS = tuple(a * b for a, b in zip(D3, D2))     # -> (6, 3, 3, 2, 1)


def anomaly_conditions_fixed_charges():
    """Build the 4x5 integer matrix of Regime B (charges fixed, multiplicities free).

    THE FOUR CONDITIONS, WRITTEN OUT
    --------------------------------
    Let n = (n_Q, n_u, n_d, n_L, n_e) be the multiplicities.  With Y fixed:

    (1) SU(3)^2 U(1)  [mixed colour anomaly]
        Each weak doublet of colour triplets contributes twice (two components),
        each colour singlet contributes once:
            2 Y_Q n_Q + Y_u n_u + Y_d n_d = 0
        Numerically:  2(1) n_Q + (-4) n_u + (2) n_d = 0
                   -> [ 2, -4, 2, 0, 0 ]

    (2) SU(2)^2 U(1)  [mixed weak anomaly]
        Each colour triplet contributes 3 times (three colours):
            3 Y_Q n_Q + Y_L n_L = 0
        Numerically:  3(1) n_Q + (-3) n_L = 0
                   -> [ 3, 0, 0, -3, 0 ]

    (3) Mixed gravitational anomaly  U(1) x (gravity)^2
        Weighted by the full state count d3*d2:
            6 Y_Q n_Q + 3 Y_u n_u + 3 Y_d n_d + 2 Y_L n_L + Y_e n_e = 0
        Numerically:  6, -12, 6, -6, 6
                   -> [ 6, -12, 6, -6, 6 ]

    (4) U(1)^3 anomaly
        SAME weights, but each hypercharge CUBED.  Because Y is fixed, Y^3 is
        just another integer coefficient -- THIS IS THE KEY POINT.  The condition
        is cubic in Y but LINEAR in n:
            6 Y_Q^3 n_Q + 3 Y_u^3 n_u + 3 Y_d^3 n_d + 2 Y_L^3 n_L + Y_e^3 n_e = 0
        Numerically:  6(1)=6, 3(-64)=-192, 3(8)=24, 2(-27)=-54, 216
                   -> [ 6, -192, 24, -54, 216 ]

    Returns
    -------
    list of list of int
        The matrix M.  The paper's Corollary states rank(M) = 4, hence
        dim ker(M) = 5 - 4 = 1, and the kernel is spanned by (1,1,1,1,1).
    """
    Q, u, d, L, e = HYPERCHARGES        # unpack in the fixed field order
    return [
        [2 * Q, u, d, 0, 0],                                  # (1) SU(3)^2 U(1)
        [3 * Q, 0, 0, L, 0],                                  # (2) SU(2)^2 U(1)
        [6 * Q, 3 * u, 3 * d, 2 * L, e],                      # (3) gravitational
        [6 * Q**3, 3 * u**3, 3 * d**3, 2 * L**3, e**3],       # (4) U(1)^3
    ]


# Module-level constant so callers can inspect the matrix without a function call.
MULTIPLICITY_MATRIX = anomaly_conditions_fixed_charges()


# ==============================================================================
# SECTION 2 -- Regime A: hypercharge unknown, the cubic factorisation
# ==============================================================================

def linear_basis(a, b):
    """Parametrise the solution space of the three LINEAR conditions of Regime A.

    In Regime A the unknowns are the five hypercharge integers and each
    multiplicity is 1.  Conditions (1), (2), (3) are linear in Y; solving them
    gives a rank-3 system on 5 unknowns, hence a 2-dimensional solution space.

    A convenient basis (verified in check_03) is

        (y_Q, y_u, y_d, y_L, y_e) = (a, -a+b, -a-b, -3a, 6a)

    IMPORTANT: these are HYPERCHARGE INTEGERS (Y = y/6), not multiplicities.
    At a=1, b=-3a they give (1,-4,2,-3,6) = 6Y of the SM. For generic (a,b)
    some entries are negative, which no multiplicity could be.

    where
        a = overall normalisation of hypercharge (the free scale),
        b = the u--d splitting (the second free direction).

    WHY THIS PARAMETRISATION
    ------------------------
    It makes the u <-> d exchange act as b -> -b, which in turn makes the
    factorisation of the cubic manifestly symmetric.  That symmetry is the
    diagnostic that catches a wrong factorisation: an expression like
    (3c0 - c1)(3c0 + 2c1) is NOT symmetric under b -> -b and therefore cannot
    be right, regardless of its coefficients.
    """
    return (a, -a + b, -a - b, -3 * a, 6 * a)


def cubic_on_basis(a, b):
    """Evaluate the U(1)^3 anomaly DIRECTLY on `linear_basis(a, b)`.

    This is the honest, unmanipulated computation: substitute the parametrisation
    into 6 Y_Q^3 + 3 Y_u^3 + 3 Y_d^3 + 2 Y_L^3 + Y_e^3 and expand.  check_03
    compares this against the claimed closed form at every integer point of a
    grid, so the closed form is verified rather than asserted.
    """
    Q, u, d, L, e = linear_basis(a, b)
    return 6 * Q**3 + 3 * u**3 + 3 * d**3 + 2 * L**3 + e**3


def cubic_factorised(a, b):
    """The claimed closed form:  A_3 = 18 a (3a - b)(3a + b).

    THREE FACTORS, THREE MEANINGS
    -----------------------------
        a = 0        ->  (0, 1, -1, 0, 0)   vector-like decoupling direction
                        (u and d carry opposite hypercharge, everything else 0)
        b = -3a      ->  (1, -4, 2, -3, 6)  chiral ray #1  (the SM assignment)
        b = +3a      ->  (1,  2, -4, -3, 6) chiral ray #2  (u <-> d of ray #1)

    The two chiral rays describe the SAME theory (they differ only by relabelling
    up and down), which is exactly the b -> -b symmetry of the product
    (3a - b)(3a + b).
    """
    return 18 * a * (3 * a - b) * (3 * a + b)


# ==============================================================================
# SECTION 3 -- Discrete R-symmetry: where the inhomogeneity comes from
# ==============================================================================

def gaugino_constant_su3():
    """The constant 2 T(adj) for SU(3), i.e. the '6' in Evans Eq. (1) and Eq. (4).

    For SU(N) with the standard normalisation T(fund) = 1/2, the adjoint index is
    T(adj) = N.  Hence 2 T(adj) = 2N, giving 2*3 = 6 for SU(3).

    PHYSICAL ORIGIN
    ---------------
    This is the GAUGINO contribution to the discrete R-anomaly.  Gauginos sit in
    the adjoint representation and there is exactly ONE copy of them, independent
    of how many fermion families exist.  That family-independence is precisely
    the inhomogeneous term the obstruction theorem says is necessary.

    IMPORTANT ATTRIBUTION NOTE
    --------------------------
    The 6 in Eq. (4) comes from the SU(3)_c gaugino ALONE.  It is NOT the sum of
    the SU(3) and SU(2) constants.  See `gaugino_constant_su2` and check_05.
    """
    return 2 * 3        # = 6


def gaugino_constant_su2():
    """The constant 2 T(adj) for SU(2), i.e. the '4' in Evans Eq. (2).

    Equals 2*2 = 4.  This is a SEPARATE constant appearing in a SEPARATE equation
    (the SU(2)_L condition), NOT an addend to the SU(3) constant.

    ARITHMETIC WARNING
    ------------------
    2*3 + 2*2 = 10, which is NOT 6.  An earlier draft of the manuscript described
    the 6 as "summed over the SU(3) and SU(2) gauginos"; that was both an
    arithmetic error and a mis-attribution.  check_05 asserts the correct
    provenance explicitly so the mistake cannot silently return.
    """
    return 2 * 2        # = 4


def evans_eq4(n_g):
    """Left-hand side of Evans Eq. (4):  6 - 4 n_g.   Must vanish mod N.

    DERIVATION FROM EVANS EQS. (1),(2),(3),(5)
    ------------------------------------------
    Write X = 3 r_10 + r_5 - 4, where r_10, r_5 are the R-charges of the SU(5)
    matter multiplets and r_u, r_d those of the two Higgs doublets.  Then

        Eq. (1)  SU(3):   6 + n_g X = 0                     (mod N)
        Eq. (2)  SU(2):   4 + n_g X + (r_u + r_d - 2) = 0    (mod N)

    The Yukawa relations Eq. (3),
        2 r_10 + r_u = 2   and   r_10 + r_5 + r_d = 2,
    give r_u = 2 - 2 r_10 and r_d = 2 - r_10 - r_5, hence
        r_u + r_d = 4 - 3 r_10 - r_5.
    Eq. (5) states r_u + r_d = 4, which forces 3 r_10 + r_5 = 0 and therefore
        X = 0 - 4 = -4.
    Substituting X = -4 into Eq. (1) yields  6 - 4 n_g = 0, i.e. Eq. (4).

    So the surviving constant is the SU(3) one, and the SU(2) constant has been
    consumed in fixing X.  check_05 replays this elimination symbolically.

    WHAT IT DOES AND DOES NOT ESTABLISH
    -----------------------------------
    Alone, Eq. (4) only EXCLUDES n_g = 1, 2 (no R-symmetry of order > 2 exists).
    It still permits n_g = 3, 4, 5.  Uniqueness of three requires Eq. (9) too.
    """
    return gaugino_constant_su3() - 4 * n_g


def evans_eq9(n_g):
    """Left-hand side of Evans Eq. (9):  2(-10 n_g + 3).   Must vanish mod N.

    This is the Z_N^R U(1)_Y^2 condition.  It is available ONLY when the GUT group
    is semi-simple and hypercharge is SM-normalised; for product-group
    unification it does not apply, and then n_g = 3, 4, 5 all survive.

    Expanding: 2(-10 n_g + 3) = -20 n_g + 6, so this condition is ALSO
    inhomogeneous, with its own family-independent constant 6.
    """
    return 2 * (-10 * n_g + 3)


# ==============================================================================
# SECTION 4 -- Six-dimensional global anomaly (homogeneous!)
# ==============================================================================

def dp_condition(n_g, n_c=3, modulus=6):
    """Test the 6d global anomaly condition  n_g (n_c + 1) = 0 (mod 6).

    ORIGIN
    ------
    For the SM propagating in two universal extra dimensions, cancellation of the
    global anomaly associated with pi_6(SU(2)) = Z_12 requires the difference of
    positive- and negative-chirality doublet counts to vanish mod 6.  With n_c
    quark doublets plus one lepton doublet per family, and identical chirality
    assignments across families, this becomes n_g (n_c + 1) = 0 mod 6.

    WHY IT IS HOMOGENEOUS
    ---------------------
    There is NO constant term: the left side is n_g times a fixed integer.  Hence
    if n_g works, so does k*n_g for any k.  At n_c = 3 the admissible values are
    3, 6, 9, 12, ... -- the condition fixes a CONGRUENCE CLASS, not a number.
    Selecting three requires minimality plus perturbativity, which are separate
    physical inputs, not consequences of the anomaly.
    """
    return (n_g * (n_c + 1)) % modulus == 0


# ==============================================================================
# SECTION 5 -- Spinor counting (constrains N_c, not N_g)
# ==============================================================================

def spinor_condition(n_c):
    """Test  4(n_c + 1) == 2**(n_c + 1).

    MEANING OF THE TWO SIDES
    ------------------------
    Left:  the number of left-handed Weyl fields in one generation of the
           n_c-extended SM, INCLUDING a right-handed neutrino.  There are
           2 n_c quark doublet components + n_c up-type + n_c down-type
           + 2 lepton doublet components + 1 charged lepton + 1 neutrino
           = 4(n_c + 1).
    Right: the dimension of a chiral spinor of SO(4m+2), which is 2^(2m) with
           2m = n_c + 1.

    The unique solution is n_c = 3, both sides equalling 16 -- the SO(10) spinor.

    IMPORTANT SCOPE LIMIT
    ---------------------
    This is a DIMENSION-MATCHING identity.  The family-independent input is the
    group-theoretic spinor dimension.  It constrains n_c and says NOTHING about
    n_g.  The related analysis in [Shrock07] obtains n_c = 3 from electromagnetic
    gauge invariance and colour asymptotic freedom, but takes n_g = 3 as an INPUT.
    """
    return 4 * (n_c + 1) == 2 ** (n_c + 1)
