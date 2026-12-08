"""
================================================================================
 wording_scan.py -- Cross-line scan for over-strong claims (a REGRESSION guard)
================================================================================

WHY THIS FILE EXISTS
--------------------
Five separate review rounds caught the same class of defect: an over-strong
claim survived in one file because the check looked for only ONE phrasing of it,
or only scanned SOME files, or used a single-line regex that missed a phrase
split across a line break.

Concrete instances that actually happened:
  * the manuscript body said "exactly when" and was fixed, but the ABSTRACT said
    "precisely when" and was missed;
  * the abstract was then fixed, but the SUPPLEMENT said "cannot select a finite
    number" while the scan looked for "never a finite";
  * "must come from a sector" was split across two source lines, so a line-based
    grep did not see it at all.

This module makes the scan systematic:
  1. it scans EVERY deliverable file, not just the main manuscript;
  2. every pattern is matched with re.DOTALL so phrases spanning line breaks are
     caught;
  3. patterns are written as SYNONYM FAMILIES, not single spellings;
  4. legitimate occurrences are handled by an explicit allow-list with reasons,
     rather than by silently narrowing the pattern.

WHAT COUNTS AS LEGITIMATE
-------------------------
Two kinds of hit are NOT defects and are allow-listed below:
  (a) genuine mathematical biconditionals, e.g. "C = 0 mod N holds exactly when
      N divides C" -- this IS an if-and-only-if and is correct;
  (b) quotations of an EARLIER ERROR made in order to refute it, e.g. a warnbox
      saying 'an earlier draft claimed ... exactly when ...; the table refutes
      that'. Removing these would delete the regression documentation.

Every allow-list entry carries a reason, so a future reader can judge whether
the exemption is still warranted.

USAGE
-----
    python src/wording_scan.py            scan and report
    python src/wording_scan.py --strict   exit 1 if any unallowed hit remains

The scan is intentionally independent of the physics checks: it guards the
PROSE, while checks.py guards the NUMBERS.
================================================================================
"""

import os
import re
import sys

# ------------------------------------------------------------------------------
# Files to scan.  Paths are relative to the repository root (parent of src/).
# ------------------------------------------------------------------------------
TARGETS = [
    "README.md",
    "dashboard.html",
    "run_all.py",
    "src/exact.py",
    "src/physics.py",
    "src/checks.py",
    "docs/visual_companion.tex",
    # The manuscript and supplement live one level above this repository when
    # developed together; they are included when present.
    "../ESM_1.tex",
    "../triplicity_EPJC.tex",
]

# ------------------------------------------------------------------------------
# Synonym families.  Each entry: (compiled pattern, human label).
# re.I | re.S  ==>  case-insensitive AND dot matches newline (cross-line).
# ------------------------------------------------------------------------------
PATTERN_SPECS = [
    # "cannot select a finite" / "cannot single out a finite" / "never a finite"
    (r"cannot\s+(?:single\s+out|select|determine|fix)\s+a\s+finite",
     "unqualified 'cannot ... a finite' (needs 'by itself' + 'unique or bounded')"),
    (r"never\s+a\s+finite", "unqualified 'never a finite'"),

    # iff-style reach claims: exactly / precisely / if and only if
    (r"(?:precisely|exactly)\s+when", "iff-style claim"),
    (r"if\s+and\s+only\s+if", "iff-style claim (spelled out)"),

    # over-narrow provenance of the constant term
    (r"only\s+(?:be\s+supplied|come)\s+from", "'only from' provenance"),
    (r"must\s+come\s+from\s+a\s+sector", "'must come from a sector'"),
    (r"removed\s+only\s+by", "'removed only by'"),

    # regime qualifier missing
    (r"are\s+of\s+this\s+type", "unqualified regime claim"),

    # the arithmetic regression, in TeX and in code spellings
    (r"2\s*\\cdot\s*3\s*\+\s*2\s*\\cdot\s*2\s*=\s*6", "bad arithmetic =6 (TeX)"),
    (r"2\s*\*\s*3\s*\+\s*2\s*\*\s*2\s*=\s*6", "bad arithmetic =6 (code)"),

    # reach permanence / priority rhetoric
    (r"cannot\s+help\s+carrying", "'cannot help carrying' (reach permanence)"),
    (r"has\s+not\s+been\s+stated", "priority claim"),
    (r"we\s+believe", "priority hedge"),
]

PATTERNS = [(re.compile(p, re.I | re.S), label) for p, label in PATTERN_SPECS]

# ------------------------------------------------------------------------------
# Allow-list: (file basename, label, reason).
# A hit is exempt only if BOTH the file and the label match an entry here.
# ------------------------------------------------------------------------------
ALLOW = [
    ("exact.py", "iff-style claim",
     "Genuine biconditional: C=0 mod N holds iff N divides C. Mathematically correct."),
    ("checks.py", "iff-style claim",
     "Same genuine biconditional inside a docstring."),
    ("checks.py", "bad arithmetic =6 (code)",
     "Quotation of the earlier error, immediately refuted; this IS the regression test."),
    ("visual_companion.tex", "iff-style claim",
     "Two hits: the genuine divisor biconditional, and a warnbox quoting the "
     "earlier 'exactly when' claim in order to refute it."),
    ("visual_companion.tex", "iff-style claim (spelled out)",
     "The warnbox TITLE 'Why this is not an if and only if' -- it names the "
     "fallacy being refuted, so the phrase must stay."),
    ("visual_companion.tex", "bad arithmetic =6 (TeX)",
     "Warnbox quoting the earlier error and stating it is wrong."),
    ("dashboard.html", "iff-style claim",
     "Genuine divisor biconditional in the explanatory lead text."),
    ("wording_scan.py", None,
     "This file necessarily contains the patterns it searches for."),
    # The README section "The prose guard" documents the three historical
    # misses verbatim, so that a reader understands why the guard exists.
    # These are quotations of past defects, not live claims.
    ("README.md", "iff-style claim",
     "Prose-guard section quoting the historical 'exactly when' / 'precisely "
     "when' miss, to explain why the guard was added."),
    ("README.md", "unqualified 'cannot ... a finite' (needs 'by itself' + 'unique or bounded')",
     "Prose-guard section quoting the historical supplement wording that was missed."),
    ("README.md", "unqualified 'never a finite'",
     "Prose-guard section quoting the pattern that failed to match the above."),
    ("README.md", "'must come from a sector'",
     "Prose-guard section quoting the phrase that was split across lines."),
]


def is_allowed(basename, label):
    """Return the exemption reason if this hit is allow-listed, else None."""
    for f, lab, reason in ALLOW:
        if f == basename and (lab is None or lab == label):
            return reason
    return None


def scan(root=None, verbose=True):
    """Scan every target file; return (unallowed_hits, allowed_hits).

    Parameters
    ----------
    root : str or None
        Repository root.  Defaults to the parent of this file's directory.
    verbose : bool
        Print a line per hit.
    """
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    unallowed, allowed = [], []

    for rel in TARGETS:
        path = os.path.normpath(os.path.join(root, rel))
        if not os.path.exists(path):
            # The manuscript/supplement may not be co-located; skip quietly.
            continue

        with open(path, encoding="utf-8") as fh:
            text = fh.read()

        base = os.path.basename(path)

        for rx, label in PATTERNS:
            for m in rx.finditer(text):
                line = text[:m.start()].count("\n") + 1
                fragment = " ".join(m.group(0).split())
                reason = is_allowed(base, label)
                record = (rel, line, label, fragment, reason)
                if reason:
                    allowed.append(record)
                    if verbose:
                        print(f"  [ALLOWED] {rel}:{line}  {label}")
                        print(f"            reason: {reason}")
                else:
                    unallowed.append(record)
                    if verbose:
                        print(f"  [DEFECT ] {rel}:{line}  {label}")
                        print(f'            matched: "{fragment}"')

    return unallowed, allowed


def main():
    print("=" * 78)
    print("WORDING SCAN -- cross-line, synonym-family, all deliverables")
    print("=" * 78)
    print()

    unallowed, allowed = scan()

    print()
    print("-" * 78)
    print(f"  defects requiring attention : {len(unallowed)}")
    print(f"  allow-listed occurrences    : {len(allowed)}")
    print("-" * 78)

    if not unallowed:
        print()
        print("  NO UNALLOWED OVER-STRONG CLAIMS FOUND.")
        print("  All deliverables are consistent with the qualified statements")
        print("  in the manuscript.")
        return 0

    print()
    print("  Action: qualify each defect to match the manuscript, or add an")
    print("  allow-list entry WITH A REASON if the occurrence is legitimate.")
    return 1 if "--strict" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
