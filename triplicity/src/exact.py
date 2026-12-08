"""
================================================================================
 exact.py -- Exact integer / rational linear algebra
================================================================================

WHY THIS MODULE EXISTS
----------------------
The central claim of the paper is a statement about the RANK of an integer
matrix and the DIMENSION of its kernel.  Such statements are worthless if
computed in floating point: a rank determination is a discontinuous function of
the matrix entries, so a rounding error of 1e-16 can turn a rank-4 matrix into a
numerically rank-5 matrix and silently destroy the conclusion.

Therefore every arithmetic operation in this repository is performed with
Python's arbitrary-precision `int` and `fractions.Fraction`.  There is no
floating point anywhere.  A reported rank of 4 is a theorem about integers, not
an estimate.

DEPENDENCIES
------------
Python standard library only (`fractions`).  Nothing to install.

PUBLIC API
----------
    rank(rows)          exact rank over the rationals
    rref(rows)          reduced row echelon form + pivot columns
    nullspace(rows)     integer basis of the kernel
    divisors(n)         all positive divisors of n, decreasing
    mat_vec(rows, vec)  exact matrix-vector product
    is_zero(vec)        exact zero test

MATHEMATICAL BACKGROUND
-----------------------
Gaussian elimination over a FIELD (here: the rationals Q) is exact because every
non-zero element is invertible.  We embed the integer matrix into Q, eliminate,
and read off the rank as the number of pivots.  The kernel is then obtained by
setting each free variable to 1 in turn and back-substituting; clearing
denominators at the end returns an INTEGER basis vector, which is what we want
to display (e.g. the diagonal ray (1,1,1,1,1)).
================================================================================
"""

from fractions import Fraction

# Explicit export list: keeps `from exact import *` predictable and documents
# the intended surface of the module.
__all__ = ["rank", "rref", "nullspace", "divisors", "mat_vec", "is_zero",
           "solve_linear"]


def solve_linear(a, b):
    """Solve a*x = b exactly for x, returning a Fraction.

    Used where a constraint must be SOLVED rather than asserted.  For example
    the discrete-symmetry elimination reduces to 4 - S = 4, i.e. (-1)*S = 0;
    solving gives S = 0 as a computed result instead of a written-down answer.

    Raises ZeroDivisionError if a == 0, since the equation is then either
    inconsistent or underdetermined and neither has a unique solution.
    """
    a, b = Fraction(a), Fraction(b)
    if a == 0:
        raise ZeroDivisionError("solve_linear: coefficient is zero; no unique solution")
    return b / a


# ------------------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------------------

def _to_fraction_matrix(rows):
    """Copy `rows`, converting EVERY entry to an exact rational.

    Doing this up front means the elimination loop never has to think about
    types: all subsequent arithmetic is Fraction arithmetic, which is exact.

    Parameters
    ----------
    rows : iterable of iterables of int/Fraction/str
        Anything Fraction() accepts.  Integers are the normal case.

    Returns
    -------
    list of list of Fraction
        A fresh matrix; the caller's data is never mutated.
    """
    return [[Fraction(x) for x in row] for row in rows]


def _gcd(a, b):
    """Euclidean greatest common divisor, defined for all integers.

    Used only to compute a common denominator when converting a rational kernel
    vector into an integer one.  We define gcd(0,0) = 1 so that the lcm fold in
    `nullspace` never divides by zero.
    """
    a, b = abs(a), abs(b)          # gcd is insensitive to sign
    while b:                       # classic Euclidean algorithm
        a, b = b, a % b
    return a or 1                  # `or 1` maps the 0 result to 1


# ------------------------------------------------------------------------------
# Row reduction
# ------------------------------------------------------------------------------

def rref(rows):
    """Reduced row echelon form over Q, together with the pivot columns.

    ALGORITHM (Gauss-Jordan)
    ------------------------
    For each column c, scanning left to right:
      1. Look for a non-zero entry in column c at or below the current row r.
         If none exists, column c is a FREE column; move to the next column
         without advancing r.
      2. Swap that row up to position r.
      3. Normalise row r so its pivot entry becomes exactly 1.
      4. Eliminate column c from EVERY other row (above AND below -- this is
         what makes the form *reduced*, not merely upper triangular).
      5. Record c as a pivot column and advance r.

    Because step 3 divides by the pivot and step 4 subtracts multiples of the
    normalised row, and because all entries are Fraction, no rounding occurs.

    Parameters
    ----------
    rows : sequence of sequences
        The matrix, row by row.  May be rectangular.

    Returns
    -------
    (matrix, pivots) : (list of list of Fraction, list of int)
        `matrix` is the RREF; `pivots` lists the pivot column indices in
        increasing order.  len(pivots) IS the rank.
    """
    m = _to_fraction_matrix(rows)

    # An empty matrix has rank 0 and no pivots; handle it before indexing m[0].
    if not m:
        return m, []

    n_cols = len(m[0])             # number of unknowns / columns
    pivots = []                    # will hold the pivot column indices
    r = 0                          # index of the next row to receive a pivot

    for c in range(n_cols):
        # --- step 1: search for a usable pivot in column c, rows r..end ------
        pivot_row = None
        for i in range(r, len(m)):
            if m[i][c] != 0:       # exact comparison, never a tolerance
                pivot_row = i
                break

        if pivot_row is None:
            # No pivot available in this column => it is a free column.
            # Crucially we do NOT advance r: the next pivot still goes to row r.
            continue

        # --- step 2: bring the pivot row into position r --------------------
        m[r], m[pivot_row] = m[pivot_row], m[r]

        # --- step 3: normalise so the pivot equals exactly 1 ----------------
        pv = m[r][c]
        m[r] = [x / pv for x in m[r]]

        # --- step 4: clear column c from all OTHER rows ---------------------
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                factor = m[i][c]
                # Row operation: R_i <- R_i - factor * R_r.
                # This preserves the solution set exactly.
                m[i] = [a - factor * b for a, b in zip(m[i], m[r])]

        # --- step 5: record and advance ------------------------------------
        pivots.append(c)
        r += 1
        if r == len(m):
            # Every row has a pivot; no further pivots are possible.
            break

    return m, pivots


def rank(rows):
    """Exact rank of `rows` over Q.

    The rank equals the number of pivots in the RREF.  This is the quantity
    that decides whether the generation number is free:

        rank 4 on 5 multiplicities  =>  nullity 1  =>  N_g completely free.
    """
    _, pivots = rref(rows)
    return len(pivots)


def nullspace(rows):
    """Integer basis of the kernel {v : rows @ v = 0}.

    ALGORITHM
    ---------
    After RREF, each pivot column is a DEPENDENT variable and each non-pivot
    column is a FREE variable.  For every free column f we build one basis
    vector:
        * set component f to 1, all other free components to 0;
        * read the dependent components directly off the RREF rows, with a
          minus sign (because the row says  x_pivot + sum(coeff * x_free) = 0).
    The resulting vector is rational.  We multiply by the least common multiple
    of all denominators to obtain an INTEGER vector, which is far easier to
    recognise physically (the diagonal ray (1,1,1,1,1) rather than fractions).

    Returns
    -------
    list of list of int
        One integer vector per free column.  The number of vectors returned is
        the nullity, i.e. n_cols - rank.
    """
    m, pivots = rref(rows)
    if not m:
        return []

    n_cols = len(m[0])
    # Free columns are exactly those that never received a pivot.
    free = [c for c in range(n_cols) if c not in pivots]

    basis = []
    for f in free:
        # Start with the zero vector and switch on the f-th free variable.
        vec = [Fraction(0) for _ in range(n_cols)]
        vec[f] = Fraction(1)

        # Back-substitute the dependent (pivot) variables.
        for row_index, pivot_col in enumerate(pivots):
            # RREF row reads: x_{pivot_col} + m[row][f] * x_f = 0
            # hence          x_{pivot_col} = -m[row][f]        (since x_f = 1)
            vec[pivot_col] = -m[row_index][f]

        # Clear denominators: lcm of all denominators, computed by folding
        # lcm(a,b) = a*b / gcd(a,b) across the vector.
        denom = 1
        for x in vec:
            denom = denom * x.denominator // _gcd(denom, x.denominator)

        # Multiply through; every entry is now an exact integer.
        basis.append([int(x * denom) for x in vec])

    return basis


# ------------------------------------------------------------------------------
# Number theory helper (used for the discrete-symmetry congruences)
# ------------------------------------------------------------------------------

def divisors(n):
    """All positive divisors of |n|, in DECREASING order.

    WHY WE NEED THIS
    ----------------
    A congruence  C = 0 (mod N)  holds precisely when N divides C.  So the set of
    admissible symmetry orders N is exactly the divisor set of C.  Enumerating
    divisors therefore solves the congruence completely, with no search bound
    and no possibility of missing a solution.

    Decreasing order is a display convention: the largest admissible N is the
    most interesting one physically.

    NOTE ON n = 0
    -------------
    Every positive integer divides 0, so the divisor set would be infinite.
    We refuse rather than return something misleading; callers must treat the
    zero case explicitly (in our application C = 6 - 4 N_g is never 0 for
    integer N_g, so this never triggers).
    """
    n = abs(int(n))
    if n == 0:
        raise ValueError("divisors(0) is infinite; handle the zero case explicitly")

    # Trial division up to sqrt(n), collecting both members of each pair.
    small, large = [], []
    i = 1
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:        # avoid duplicating a perfect square root
                large.append(n // i)
        i += 1

    return sorted(small + large, reverse=True)


# ------------------------------------------------------------------------------
# Small exact utilities
# ------------------------------------------------------------------------------

def mat_vec(rows, vec):
    """Exact matrix-vector product, returned as a list of Fraction.

    Used to VERIFY that a claimed kernel vector really is annihilated by the
    matrix, rather than trusting the elimination that produced it.
    """
    return [sum(Fraction(a) * Fraction(b) for a, b in zip(row, vec)) for row in rows]


def is_zero(vec):
    """True iff every entry is EXACTLY zero (no tolerance, no epsilon)."""
    return all(Fraction(x) == 0 for x in vec)
