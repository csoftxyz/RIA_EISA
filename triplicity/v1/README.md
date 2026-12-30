# Route A

 PLB Submission Package

**Title:** A percent-level naturalness ceiling and the geometry–seesaw obstruction in three-family SO(10) orbifold GUTs

**Status:** PLB-standard revised Letter + Supplementary Material + reproducibility package  
**Date:** 2026-12-30 (revision); audit verification rerun 2026-12-30

## Package contents

```text
routeA_PLB_submission/
├── README.md
├── MANIFEST.md
├── PLB_REVISION_NOTES.md
├── manuscript/
│   ├── routeA_PLB_letter.tex        # PLB/elsarticle source
│   ├── routeA_PLB_letter.pdf        # compiled Letter (9 pages, tectonic + elsarticle)
│   └── routeA_PLB_letter.md         # readable Markdown version
├── supplement/
│   ├── routeA_PLB_supplement.md     # detailed proofs + figures
│   ├── routeA_PLB_supplement.tex    # LaTeX source generated from the Markdown
│   ├── routeA_PLB_supplement.pdf    # compiled Supplement (26 pages, Figs. S1–S6 embedded)
│   ├── verification_atlas.md        # all 234 Sections and per-Section PASS counts
│   ├── verification_assertions.csv  # all 2418 assertions, one row each
│   └── CODE_INDEX.md                # all 257 top-level functions with line ranges
├── figures/
│   ├── fig2_PLB_joint_squeeze.pdf    # main Letter figure (PLB Fig. 1, three-panel joint squeeze)
│   ├── fig1_PLB_obstruction_map.pdf  # Supplement/historical obstruction map
│   ├── fig1_PLB_obstruction_map.png  # 400-dpi raster fallback
│   ├── fig1_PLB_no_go_overview.png    # legacy 3D-style overview (kept for provenance)
│   ├── figS1_model_skeleton_3d.png  # orbifold skeleton
│   ├── figS2_no_go_tree_3d_full.png # complete leaf-by-leaf 3D no-go tree
│   ├── figS2b_no_go_tree_3d_branches.png
│   ├── figS3_75_vacuum_candidates_3d.png
│   ├── figS4_126_projection_3d.png
│   ├── figS5_proton_decay_bounds_3d.png
│   └── figS6_audit_workload_3d.png  # 234-section workload map
├── code/
│   └── verify_routeA.py             # full 34,764-line code; Sections 1–234
├── logs/
│   ├── verification_summary.txt     # final re-run summary and counters
│   ├── audit_statistics.json        # machine-readable workload statistics
│   ├── routeA_verification_output.txt
│   ├── routeA_rerun_stdout.log
│   └── routeA_rerun_stderr.log
├── reports/
│   ├── routeA_stage3_report.md
│   ├── routeA_auto_progress.md
│   └── routeA_change_log.md
└── scripts/
    ├── make_PLB_obstruction_map.py   # regenerates the clean PLB Fig. 1 (matplotlib)
    ├── check_PLB_package.py          # static checks of refs/figures/abstract/supplement
    ├── md_to_tex_supplement.py      # converts the Supplement Markdown to LaTeX
    ├── make_routeA_figures.py       # regenerates supplementary figures (matplotlib/numpy)
    ├── build_verification_atlas.py  # builds atlas, CSV, code index, stats
    ├── run_verify.ps1               # PowerShell re-run helper
    └── requirements-figures.txt     # only for figure regeneration
```

## Reproduction & AI declaration (2026-12-30, latest)

- **Full code re-run** was executed in a clean copy of this package (`../rerun_20261230/pkg`). Under Python 3.12.10 the main audit `code/verify_routeA.py` reproduces the archived log (produced on Python 3.13) **byte-for-byte** (identical MD5, 2418 PASS / 0 FAIL); the converter `scripts/md_to_tex_supplement.py`, the atlas builder `scripts/build_verification_atlas.py`, and all figure scripts reproduce their archived outputs byte-for-byte (the two PDF figures differ only in the embedded `CreationDate` timestamp). Under Python 3.14.6 the output differs in 104 machine-precision float-tail lines (1e-15–e-11) and one FAIL, traced to an over-tight absolute tolerance `|m1 − 6.808783e-11| < 1e-16` on the near-zero lightest-neutrino mass obtained via `sqrt(max(0,x))`; that value is **not cited anywhere** in the Letter or Supplement, and every quoted headline number (2.00603%, 6.3627%/6.193%, m_Z′/M_GUT ≥ 0.449, Σmν, m_ββ, …) is identical across versions. The single FAIL is a cross-interpreter reproducibility artifact, not a physics discrepancy. See `PLB_REVISION_NOTES.md`.
- **Elsevier generative-AI declaration** added to the Letter (`routeA_PLB_letter.tex` / `.md`, after Data availability): Qwen AI assistant was used to cross-check the verification code, re-run the audit scripts and improve readability; the authors reviewed and edited the content and take full responsibility. Letter PDF recompiled (still 9 pages). Checker: RESULT PASS (abstract 220 / body 1993 / bibitems=cites=14).

## PLB final round (2026-12-30): compiled PDFs

- **`manuscript/routeA_PLB_letter.pdf`** (9 pages) and **`supplement/routeA_PLB_supplement.pdf`** (26 pages, Figs. S1–S6 embedded) compiled in-package with tectonic 0.17.0 + the official `elsarticle.cls`; compilation log shows zero undefined references and zero missing figures.
- New pure-stdlib converter `scripts/md_to_tex_supplement.py` turns the Supplement Markdown into `supplement/routeA_PLB_supplement.tex` (headings, math, pipe tables, lists, figures with captions, reference list); rerunnable after any Markdown edit.
- Dead label `sec:discussion` removed from the Letter source (never referenced; the compile log confirmed it was the only unreferenced label).
- Abstract word counts re-checked: tex 220 / md 206, both under the PLB 250-word limit; the 6.4% abstract figure is consistent with the 6.3627%/6.193% values in Supplement S2.3/S2.4.

## PLB slim-Letter revision (2026-12-30, latest)

- **Letter slimmed to ~2000 body words** (220-word abstract, 14 references, one figure, five sections): the former 1059-word §4.1 and all secondary scans were moved to **Supplement §S12**, which now collects the relocated numerical evidence and derivation details. The Letter states only the three structural results (exact 75 runaway plus 2.006% ceiling; T²/Z_N fixed-point–bulk-seesaw exclusion; perturbativity-forced heavy Z′), the conditional predictions, and one joint-squeeze figure.
- **Abstract EFT qualifier added**: the 2.006% ceiling is stated for the F-term-complete quartic-plus-singlet effective potential, with the sextic/reversed-mass extensions bounded only “in the controlled range”; the UV-sensitive large-A caveat remains explicit in the body and Supplement.
- **Classic literature added**: Masiero–Nanopoulos–Tamvakis–Yanagida (Phys. Lett. B 115 (1982) 380) for the 75 missing-partner tradition and Derendinger–Kim–Nanopoulos (Phys. Lett. B 139 (1984) 170) for flipped SU(5) as the brane-localization contrast; all 14 bibitems are cited.
- **Consistency fixes**: tanβ threshold for M_S>100 TeV is now tanβ≳20 everywhere (Letter text, figure caption, Supplement), replacing the inconsistent tanβ≳22 / tanβ≥30 wording; Supplement stale counters 222/231/229 updated to 234 Sections / 234 bars.
- **Checker updated** to enforce the slim-Letter contract (abstract ≤220 words, Letter body ≤2600 words, headline numbers in the Letter, full scan numbers in Supplement §S12). Result: RESULT: PASS with abstract_words=220, letter_body_words=1993, bibitems=14 cites=14.

## PLB revision highlights (2026-12-30)

- Rewritten as a conditional obstruction audit: title, abstract, and scope explicitly restrict claims to the minimal completion; the slimmed Letter has **Anomaly-free skeleton and scope** as Sec. 2.
- Removed the main-text table; the Letter now has a single main figure, the three-panel joint squeeze `fig2_PLB_joint_squeeze.pdf`/`.png`. The earlier 2D obstruction map `fig1_PLB_obstruction_map.*` is legacy/historical and is NOT used in the current Letter.
- Expanded references from 2 to 12, with explicit literature context and an **audited escape routes** section (`SU(2)_{4+}`, 126 missing-partner DTS, Wilson lines, non-minimal UV).
- Distinguished execution status (`PASS`) from physics outcome, and separated 2,418 assertions from 49 obstruction leaves.
- **Section 218:** quantified the 75 vacuum-selection valley: at A=5, T0 wins only for 1.0441<C<1.5420; best margin is 0.94% of |V(T0)|, bounded by G1 below and M1 above.
- **Section 219:** extended the scan over A=3–500: every A has a finite island, but the best relative margin rises from 0.48% to 2.00% at A=500 and never exceeds 2.01%, so varying the soft ratio cannot make T0 natural.
- **Section 220:** derived the analytic large-A limit instead of extrapolating: the deepest branch has V_min = -27 A^4 c3^4/[256(C+9q4)^3], giving a closed-form max-min cap of 2.00603% at the G1-M1 crossing C* = 0.59427; exact minimization at A=10^6 matches to <1e-8.
- **Section 221:** bounded the EFT validity of that cap: at C* the T0 minimum sits at x = -1.10 (A=5) and x = -79.46 (A=500), with cubic/quartic ratio tending to -4/3. A dim-5 operator x^5/M is suppressed at A=5 (|x|/M=0.11 for M=10) but unsuppressed at A=500 (7.95), so the global-A statement is exact for the minimal quartic-truncated model while the large-A end is UV-sensitive; the controlled A≈5 benchmark still gives only 0.94% margin.
- **Section 223:** corrected the proton-decay bound direction and span: the conservative Frobenius required scale is 0.77-4.79e3 TeV (0.7719, 2.859, 20.97, 637.88, 4792.19 TeV for tanbeta=3,5,10,30,50), not (0.77-4.8)e3 TeV; at M_S=100 TeV only tanbeta ≳ 20 is excluded by that conservative estimate. The chirality-suppressed 2x2 block lowers the required scale to M_S>=0.3014 TeV (not M_S<=0.3 TeV): at 100 TeV tau/tau_SK=1.10e5 and for c11 it is 7.7e11, so flavor-conserving dim-5 is harmless and only O(1) sfermion flavor mixing restores the conservative bound.
- **Section 224:** closed the sign loophole in the 75 potential: with V=+x²-Ac₃x³+(C+9q₄)x⁴ the origin is stable and D stays at V=0 (no runaway), but the best global T0 margin is only 6.3627% at A=6.11, C=0.0205 (gaps D/Sp4/M1/G1=0.0153894/0.008194/0.0010095/0.0009792); the T0 island closes before C=0.9, and at A=10⁶, C*=0.5942655681 the margin returns to 2.00602899%. Thus the sign of m75² is not a loophole for natural T0; no new positive physics is claimed.
- **Section 225:** corrected the UV-dimension/exactness boundary of the 75 flat direction: with Q(75)=1, Q(S)=9 mod 12 no dimension-3 S^m tr(Phi^n) term is invariant (tr Phi^3 is forbidden), so the leading terms S tr(Phi^3) and S^4 are dimension 4 and require 1/M_*. Along D all S^m tr(Phi^3) terms vanish; the first allowed D-lifting operator is dimension-8 S^2 tr(Phi^6) (tr D^6=10, P75(D^5)=D), giving with the quartic normalization |κ s/M_*| = 1 (and κ ≥ 1 for s ≤ M_*) a squared relative correction at most (M_GUT/M_*)⁶ = 1.9×10⁻⁷ at M_* = 2.622×10¹⁷ GeV (<10⁻⁴ for M_* > 4.64 M_GUT), but O(1) at M_* = M_GUT. The exactness claim is therefore a leading-Z12 EFT statement with cutoff M_*; the paper no longer calls S tr(Phi^3) renormalizable.
- **Section 222:** closed the |F_S|^2 truncation gap: with W=κ S tr(Φ³), the full singlet F-term adds K c3² x⁶ + 2√K y c3 x³ + y² (K=κ²≥0); the cross term is absorbed into A and y² is direction independent, so only a non-negative sextic remains. It vanishes on D and cannot rescue T0: the optimized A=5 margin falls from 0.936% (K=0) to 0.867% (K=1) and 0.780% (K=3), while over K=0.01–10 and A=5–500 the maximum is 1.8562% at K=0.01, A=35, below the 2.00603% quartic cap; for K>0 the large-A gaps vanish. The 2.006% cap is thus a uniform upper bound for the F-term-complete singlet potential, not a truncation artifact.
- **Section 226:** added the singlet-coupling bound: \(C=\lambda^2m_{Z'}^2/(M^2+m_{Z'}^2)<\lambda^2\), so an \(O(1)\) perturbative \(\lambda\le1\) implies \(C<1\). The \(A=5\) island \(1.0441<C<1.5420\) is then inaccessible (lower edge needs \(\lambda>1.0218\)); the \(C<1\) branch starts at \(A_{\min}=5.19\) with best margins \(1.1137\%\) at \(A=7\), \(C=0.999\), and \(1.5604\%\) at \(A=10\), \(C=0.814\), while the large-\(A\) optimum \(C_*=0.59427\) needs only \(\lambda\ge0.7709\) and stays under the \(2.00603\%\) cap. Retaining the \(0.94\%\) \(A=5\) point requires \(\lambda>1.02\); this constrains the singlet UV completion but is not a new positive-physics prediction.
- **Section 227:** finite \(\lambda\) maps \(r=m_{Z'}^2/M^2>0\) onto \(0<C<\lambda^2\), truncating the \(A=5\) island to \(1.0440347<C<\min(1.5420733,\lambda^2)\). Retaining the full \(0.9358\%\) island requires \(\lambda>1.241802\), not merely \(1.0218\): \(\lambda=1.05/1.10/1.20\) reach only \(0.1612\%/0.4241\%/0.8711\%\); reaching \(0.25\%/0.50\%/0.75\%\) needs \(\lambda>1.0663/1.1155/1.1706\); at \(C=1.48\), \(\lambda=1.25\) needs \(m_{Z'}^2/M^2=17.94\) while \(m_{Z'}=M\) needs \(\lambda=1.7205\). Still below \(\sqrt{4\pi}=3.54\); these are O(1) perturbative couplings, so the constraint excludes only the restricted \(\lambda\le1\) benchmark and does not forbid \(A=5\).
- **Section 228:** showed that the single-coupling algebra allows an O(1) mapping: at \(\lambda=1.5\), the full \(0.9358\%\) island maps to \(0.8657<m_{Z'}^2/M^2<2.1783\) (\(0.930<m_{Z'}/M<1.476\)), with \(r=1.9221\) at the best point and \(\lambda>1.7562\) for \(m_{Z'}\le M\). This is only an algebraic mapping; Section 229 shows the full 75-component running makes it non-perturbative.
- **Section 229:** corrected the naive single-coupling \(\sqrt{4\pi}\) assessment by including the full \(\mathbf{75}\) multiplicity. With \(C_2(\mathbf{75})=8\) and \(N=75\), \(\beta_\lambda/\lambda=[316\lambda^2-2g^2C_2]/(16\pi^2)\). At \(\lambda=1.5\), \(\beta_\lambda/\lambda=4.45\) and the Landau pole is only 0.112 e-folds (factor 1.12) above \(M_{\rm GUT}\); requiring it above \(10(100)\,M_{\rm GUT}\) gives \(\lambda<0.3495(0.2615)\). Since this ceiling has \(\lambda^2=0.1221<C_{\rm low}=1.044\), the \(A=5\) island is excluded in the perturbative 4D EFT and the minimal singlet completion is re-closed absent new physics below \(M_*\) or a non-perturbative UV completion.
- Supplement: added S0.1 assumptions/audited escape routes, explicit Z12 Yukawa benchmark coefficients, general 4x4 DTS determinant and benchmark table, proton-decay formula, and S11 literature comparison/audited alternatives.

## Verification

The final verification was run from the original working directory on 2026-12-30:

```powershell
python verify_routeA.py
```

Result: **EXIT=0, 2418 PASS, 0 FAIL** on the final 2026-12-30 rerun (serial execution; not a benchmark).
The output file is `logs/routeA_verification_output.txt` (**763,180 bytes**; 753,686 text characters).

Workload recorded in `logs/audit_statistics.json`:
- **234 Sections**, **2,418 PASS assertions**, **0 FAIL**
- **34,764 lines** of pure-standard-library Python, **1,787,543 bytes**
- **257 top-level functions**, **1,144 total functions**
- **2,218 `check(...)` call sites** plus 18 raw `assert` statements
- complete CSV: `supplement/verification_assertions.csv` (2,418 rows)
- complete section atlas: `supplement/verification_atlas.md`
- complete code index: `supplement/CODE_INDEX.md`

Note: `PASS` means an assertion executed as expected, not that the model is viable. The 2,418 assertions include consistency, regression, and numerical-convergence checks; they are not 2,418 independent no-go theorems. The physics map has 9 branches and 49 obstruction leaves, shown in `figures/fig1_PLB_obstruction_map.*` (legacy/historical, not in the Letter) and `figS2_no_go_tree_3d_full.png`. The full assertion-by-assertion record and CSV are included so that the editor can verify that all attempted routes are covered, not a selected subset.

## Reproducing the paper and figures

1. **Run the pure-stdlib audit** (Python 3.13; no third-party packages):
   ```powershell
   cd code
   python verify_routeA.py
   ```
   The script writes `routeA_verification_output.txt` in its own directory.

2. **Regenerate figures** (optional; requires `matplotlib` and `numpy`):
   ```powershell
   python -m pip install -r scripts/requirements-figures.txt
   python scripts/make_routeA_figures.py
   ```

3. **Compile to PDF** (done 2026-12-30; both PDFs are included in the package):
   ```powershell
   # Letter: needs an elsarticle-capable LaTeX installation
   cd manuscript
   pdflatex routeA_PLB_letter.tex
   pdflatex routeA_PLB_letter.tex
   # Supplement: regenerate the LaTeX source, then compile
   python ..\scripts\md_to_tex_supplement.py
   cd ..\supplement && pdflatex routeA_PLB_supplement.tex && pdflatex routeA_PLB_supplement.tex
   ```
   The LaTeX sources expect the figures at `../figures/` (`\graphicspath{{../figures/}}`). This package was compiled with tectonic 0.17.0 + the official `elsarticle.cls`, producing `manuscript/routeA_PLB_letter.pdf` (9 pages) and `supplement/routeA_PLB_supplement.pdf` (26 pages).

## Notes

- No active scheduled Route A tasks remain; the automated Route A progression has been stopped.
- Author list and affiliations are supplied in both manuscript formats (no placeholders).
- The supplement is written in Markdown and references the figures with relative paths `../figures/...`.
- The full 3D no-go tree is `figures/figS2_no_go_tree_3d_full.png`; `figures/fig1_PLB_no_go_overview.png` is legacy/historical only and is not used in the current Letter.
- **Sections 233–234 (theorem-level additions):** crystallographic Z_N scan fixes N=3 for three fixed points and excludes bulk 126 singlet seesaw for every nontrivial twist; diagonal Cartan 75 involutions form one S5 orbit of 12 5-cycle sign patterns, all exact cubic F-flat runaways. Letter title/abstract now headline the 2.006% naturalness ceiling and geometry–seesaw obstruction.
