#!/usr/bin/env python3
"""
================================================================================
 run_all.py -- Run every verification check and write an auditable log
================================================================================

WHAT THIS DOES
--------------
Runs the nine checks in `src/checks.py`, prints a summary to the console, and
writes the FULL evidence (every matrix, rank, divisor set and assertion) to
`logs/verification_log.txt`.  A machine-readable summary is written to
`logs/summary.json`.

The log is the deliverable: it contains the actual computed numbers, so a
referee can audit the claims without re-running anything.

HOW TO RUN
----------
    python run_all.py

No third-party packages are required.  Python 3.8+ is sufficient.  The script
adds `src/` to the import path itself, so it works from any directory.

EXIT STATUS
-----------
    0   every check passed
    1   at least one check failed (details in the log)

This makes the script usable as a regression test in continuous integration.
================================================================================
"""

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

# --- Make src/ importable regardless of the working directory -----------------
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from checks import ALL_CHECKS          # noqa: E402  (import after path setup)


def banner(text, char="=", width=78):
    """Return a visually separated banner line for the log."""
    return char * width + "\n" + text + "\n" + char * width


def main():
    """Execute all checks, write logs, and return a process exit code."""
    started = time.time()

    # Prepare the log directory.  exist_ok=True keeps re-runs idempotent.
    log_dir = os.path.join(HERE, "logs")
    os.makedirs(log_dir, exist_ok=True)

    lines = []          # accumulates the full text log
    results = []        # accumulates Result objects for the JSON summary

    # --- Header: provenance of the run ---------------------------------------
    lines.append(banner("TRIPLICITY -- VERIFICATION LOG"))
    lines.append("")
    lines.append("Purpose : exact-arithmetic verification of the numerical claims")
    lines.append("          covered by the nine checks in 'A homogeneity obstruction")
    lines.append("          to deriving the number of fermion generations'.")
    lines.append("Scope   : claims outside these checks (experimental limits, the")
    lines.append("          Landau-pole bound) are quoted from sources, not recomputed.")
    lines.append("")
    lines.append("Generated : " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    lines.append("Python    : " + platform.python_version())
    lines.append("Platform  : " + platform.platform())
    lines.append("Arithmetic: Python int / fractions.Fraction in all numerical checks;")
    lines.append("            floating point is used only for wall-clock timing.")
    lines.append("Dependencies: standard library only")
    lines.append("")

    # --- Run each check ------------------------------------------------------
    for fn in ALL_CHECKS:
        lines.append(banner(fn.__name__.upper(), char="-"))
        lines.append("")

        # A check may raise; we catch so that one failure does not hide the rest.
        try:
            res = fn()
        except Exception as exc:                      # pragma: no cover
            lines.append(f"  [ERROR] check raised {type(exc).__name__}: {exc}")
            lines.append("")

            class _Failed:
                name = fn.__name__
                passed = False
                summary = f"raised {type(exc).__name__}: {exc}"
                details = []
            res = _Failed()

        # Emit every evidence line the check produced.
        lines.extend(res.details)
        lines.append("")
        verdict = "PASS" if res.passed else "FAIL"
        lines.append(f"  VERDICT: {verdict} -- {res.summary}")
        lines.append("")
        results.append(res)

        # Console progress: one line per check.
        print(f"[{verdict}] {res.name}: {res.summary}")

    # --- Overall summary -----------------------------------------------------
    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)
    elapsed = time.time() - started

    lines.append(banner("SUMMARY"))
    lines.append("")
    for r in results:
        lines.append(f"  {'PASS' if r.passed else 'FAIL'}  {r.name}")
    lines.append("")
    lines.append(f"  {n_pass} / {n_total} checks passed")
    lines.append(f"  elapsed: {elapsed:.2f} s")
    lines.append("")
    if n_pass == n_total:
        lines.append("  ALL CHECKS PASSED.")
        lines.append("  Every numerical claim covered by the nine checks is reproduced exactly.")
        lines.append("  Claims outside their scope are quoted from the sources, not recomputed.")
    else:
        lines.append("  SOME CHECKS FAILED -- see the FAIL entries above.")
    lines.append("")

    # --- Write the text log --------------------------------------------------
    log_path = os.path.join(log_dir, "verification_log.txt")
    with open(log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))

    # --- Write the machine-readable summary ----------------------------------
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "arithmetic": "exact integer / rational (fractions.Fraction); no floating point",
        "checks_total": n_total,
        "checks_passed": n_pass,
        "all_passed": n_pass == n_total,
        "elapsed_seconds": round(elapsed, 3),
        "checks": [
            {"name": r.name, "passed": bool(r.passed), "summary": r.summary}
            for r in results
        ],
    }
    json_path = os.path.join(log_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("")
    print(f"{n_pass}/{n_total} checks passed in {elapsed:.2f}s")
    print(f"Full log : {log_path}")
    print(f"Summary  : {json_path}")

    # ------------------------------------------------------------------
    #  Prose guard: the numeric checks above verify the NUMBERS; this
    #  scan verifies the WORDING across every deliverable.  It exists
    #  because over-strong claims repeatedly survived in one file while
    #  being fixed in another (abstract vs body, supplement vs main text).
    # ------------------------------------------------------------------
    print("")
    print("-" * 74)
    print("Prose guard: cross-line scan for over-strong claims")
    print("-" * 74)
    wording_rc = 0
    try:
        import wording_scan
        bad, ok = wording_scan.scan(verbose=False)
        print(f"  unallowed defects : {len(bad)}")
        print(f"  allow-listed      : {len(ok)}")
        for rel, line, label, frag, _ in bad:
            print(f"  [DEFECT] {rel}:{line}  {label}  \"{frag}\"")
        if bad:
            wording_rc = 1
            print("  -> qualify these to match the manuscript, or allow-list with a reason.")
        else:
            print("  wording consistent across all deliverables.")
        # Record the prose-guard outcome in the machine-readable summary too.
        summary["wording_scan"] = {
            "unallowed_defects": len(bad),
            "allow_listed": len(ok),
            "clean": not bad,
        }
        with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")
    except Exception as exc:                       # pragma: no cover
        print(f"  [WARN] prose guard could not run: {type(exc).__name__}: {exc}")

    return 0 if (n_pass == n_total and wording_rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
