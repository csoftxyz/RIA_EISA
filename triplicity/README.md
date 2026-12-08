# Triplicity — Exact Verification Suite

**Companion code for:** *A homogeneity obstruction to deriving the number of fermion generations*

Yuxuan Zhang (Jilin University), Weitong Hu (Aviation University of Air Force), Wei Zhang (Jilin University)

---

## What this repository establishes

Anomaly cancellation cannot determine the number of fermion generations, and the reason is structural rather than accidental. Consistency conditions built as sums of a fixed per-family contribution are **homogeneous** in the family multiplicities, so their solution set is closed under integer rescaling. Such conditions can fix ratios or congruence classes, but never a unique or bounded generation number.

Pinning the number therefore requires a **family-independent term**, supplied by a non-replicated dynamical sector, a group-theoretic datum, or topological data. This repository verifies, in exact arithmetic, every numerical claim covered by its nine checks.

**Result: 9 / 9 checks passed.** Every numerical claim covered by the nine checks is reproduced exactly.
Claims outside their scope (experimental limits, the Landau-pole bound) are quoted from the sources, not recomputed — see *Scope* below.

---

## Quick start

### Windows — one click

Double-click **`run_all.bat`**.

The script locates a Python 3 interpreter, runs all nine checks, writes the logs, prints a PASS/FAIL banner, and offers to open the log and the visual dashboard.

From a terminal:

```bat
run_all.bat            normal run, prompts at the end
run_all.bat --quiet    no prompts, no pause (for scripting / CI)
```

Exit codes: `0` all passed · `1` a check failed · `2` no Python found.

### Any platform

```bash
python run_all.py
```

**Requirements:** Python 3.8 or newer. **No third-party packages** — standard library only.

---

## What you get

| Path | Contents |
|---|---|
| `run_all.bat` | Windows one-click runner |
| `run_all.py` | Cross-platform entry point |
| `src/exact.py` | Exact integer / rational linear algebra |
| `src/physics.py` | Physical input: matrices and equations, with sources |
| `src/checks.py` | The nine verification checks |
| `src/wording_scan.py` | Cross-line prose guard against over-strong claims |
| `logs/verification_log.txt` | Full evidence: every matrix, rank, divisor set, assertion |
| `logs/summary.json` | Machine-readable verdicts |
| `dashboard.html` | Interactive visual console (open in any browser) |
| `docs/visual_companion.tex` | Illustrated guide to the physics **and to every line of code** |
| `docs/visual_companion.pdf` | Compiled companion document |

---

## The three design decisions

**1. Exact arithmetic only.** Rank is a discontinuous function of matrix entries: a floating-point rounding error can change a rank and silently destroy the conclusion. Every operation in the numerical verification uses Python `int` or `fractions.Fraction`; there is no floating point in any rank, kernel, divisor or congruence computation. (The runner does use `time.time()` for wall-clock timing, which is reporting only and enters no result.)

**2. Standard library only.** No NumPy, no SymPy. A referee can run this with a bare Python installation, and there is no dependency version to argue about.

**3. Evidence, not testimony.** Checks do not print "OK". They carry the actual matrices, ranks and divisor sets into the log, so the log can be audited without re-running anything.

---

## The nine checks

| # | Check | Establishes |
|---|---|---|
| 01 | `homogeneity_obstruction` | Rescaling closure; the 6d condition gives a congruence class, not a number |
| 02 | `rank_and_kernel` | rank 4, nullity 1, kernel = diagonal ray → generation number exactly free |
| 03 | `cubic_factorisation` | `18a(3a−b)(3a+b)` verified on 169 integer points, plus the `b → −b` symmetry |
| 04 | `universality_crosscheck` | Brute force over 16 807 tuples agrees; diagonal valid up to k = 10⁹ |
| 05 | `evans_constant_provenance` | The constant 6 is the SU(3) gaugino alone; guards `2·3+2·2 = 10` |
| 06 | `evans_table1_and_uniqueness` | Published table reproduced exactly; uniqueness requires the second condition |
| 07 | `hypercharge_residue_classes` | Residue sets `{0,1,3,4}` (RH) and `{0,1,2,3}` (LH) both verified — **additional check**, see note below |
| 08 | `spinor_and_sterile_direction` | Spinor condition fixes N_c = 3 uniquely; a sterile singlet raises nullity to 2 |
| 09 | `regime_separation` | Charge-space nullity 3 vs multiplicity-space nullity 2; guards the n/y symbol confusion |

**Note on check 07.** The residue-class comparison is an *additional* check: the
manuscript quotes the representation-dependent rule $Y \equiv r_2/2 - r_3/3 \pmod{\mathbb{Z}}$
but does not tabulate the two convention-dependent residue sets. The check is
included because an earlier review mistook a convention difference for an error in
the source, and we wanted the arithmetic on record. It supports the manuscript's
convention statement rather than a separate claim in it.

Checks 05, 07 and 09 are **regression tests**: they exist because earlier drafts contained, respectively, an arithmetic/attribution error, a convention confusion, and a conflation of the charge and multiplicity regimes. All are asserted explicitly so the errors cannot silently return.

### The prose guard

`run_all.py` also runs `src/wording_scan.py`, which checks the **wording** rather than the numbers. It exists because an over-strong claim repeatedly survived in one file while being fixed in another:

- the body said "exactly when" and was fixed, but the abstract said "precisely when";
- the abstract was fixed, but the supplement said "cannot select a finite number" while the scan looked for "never a finite";
- "must come from a sector" was split across two source lines, so a line-based search missed it entirely.

The guard therefore scans **every deliverable**, uses **synonym families** rather than single spellings, and matches with `re.DOTALL` so phrases spanning line breaks are caught. Legitimate occurrences — genuine mathematical biconditionals, and quotations of an earlier error made in order to refute it — are handled by an explicit allow-list, each entry carrying a reason.

Run it alone with:

```bash
python src/wording_scan.py --strict
```

---

## Two conventions that must not be confused

### The two regimes of the anomaly conditions

The *same* four conditions have different mathematical characters depending on what is unknown:

- **Regime A** — hypercharges unknown, multiplicities fixed to 1. Three conditions are linear in Y, one is **cubic** in Y. The cubic is what quantises hypercharge.
- **Regime B** — hypercharges fixed to SM values, multiplicities unknown. Now Y and Y³ are constants, so **all four conditions are linear and homogeneous** in the multiplicities.

The obstruction lives in Regime B. The manuscript's corollary is explicitly qualified "with hypercharges *fixed*".

### Left-handed versus right-handed hypercharges

This repository uses the **all-left-handed Weyl convention**: a right-handed field of hypercharge Y is replaced by its conjugate, which is left-handed with −Y. Hence `u^c` carries −2/3 and `d^c` carries +1/3.

The source literature on hypercharge quantisation often uses the right-handed convention with `Q_em = I₃ + Y`. In that convention the SM residue set is `{0,1,3,4}`; in the left-handed convention it is `{0,1,2,3}`. **Both are correct.** `check_07` computes both and asserts each.

Note in particular: −1/3 ≡ **4/6** (mod 1), not 2/6.

---

## Scope — what this does *not* claim

Established here: the rank and kernel statements, the cubic factorisation, the divisor sets and their intersections, the spinor uniqueness, and the convention arithmetic.

**Not** established here, and not claimed:

- the bordism classification underlying the topological route — we verify only a *linear-algebra analogue* of one of its freedoms, not the five-dimensional spin-bordism argument itself;
- the Landau-pole exclusion of N_g ≥ 6 — taken as an input from the cited source, not computed;
- experimental limits — quoted from the cited experimental papers, not recomputed.

---

## Visual materials

**`dashboard.html`** — an interactive console. Open it in any browser; no server needed. It renders the real run data from `logs/summary.json`, lets you drag the family number to see the homogeneous condition stay at zero while the inhomogeneous one breaks, and shows a log excerpt for each check.

**`docs/visual_companion.pdf`** — an illustrated document with vector figures covering the physics and a full line-by-line walkthrough of every module and every check.

To rebuild the PDF:

```bash
xelatex docs/visual_companion.tex
```

Requires a TeX distribution with TikZ, tcolorbox and listings. No system fonts are required: the document uses the TeX-distributed Latin Modern families.

---

## Reproducing the log

The log is generated, never hand-written. To regenerate:

```bash
python run_all.py
```

The script exits non-zero if any check fails, so it can be used directly as a CI regression test.

---

## Citation

If you use this code, please cite the accompanying paper. Repository:
`https://github.com/csoftxyz/RIA_EISA/tree/main/triplicity`

## Licence

Released for scholarly verification and reuse. Please retain attribution to the authors and the accompanying paper.
