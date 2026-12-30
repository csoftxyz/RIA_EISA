# v1 — Route A verification suite

Companion code for the Physics Letters B submission:

**Geometry–seesaw exclusion and conditional naturalness bounds in three-family SO(10) orbifold GUTs**

## What this suite verifies

A pure-standard-library Python audit (234 Sections, 2,418 PASS assertions, 0 FAIL, 4 NOTE) of a three-family SO(10) orbifold GUT on T²/Z₃ with a bulk **75** adjoint. `PASS` means an assertion executed as expected, **not** that the model is viable.

Headline results reproduced by the code:

| Claim | Where in the log |
|---|---|
| Three fixed-point families force N=3 on crystallographic T²/Z_N; every nontrivial SU(5) twist projects out the bulk 126 singlet (gcd(5,N)=1) | Sec. 233 |
| Diagonal Cartan 75 involutions: exactly 12 five-cycle sign patterns, one S₅ orbit, D²=I, tr D³=0, exact cubic F-flat runaways | Sec. 234 |
| Negative-mass branch: analytic large-A vacuum-margin cap 2.00602899% at C*=0.5942655681; F-term-complete sextic does not raise it | Secs. 219–222 |
| Positive-mass branch survivor: 6.362676% at A=6.11, C=0.0205 (K=0); 6.193% at K=0.05; full 74-dim angular Hessian positive (min 0.616) | Secs. 224, 231–232 |
| β_λ/λ = [316λ² − 2g²C₂(75)]/(16π²), 316=4N+16 (N=75; adopted one-loop convention, robustness discussed in Letter §3.3), C₂(75)=8 derived from l(75)=25; Landau pole 0.1117 e-folds at λ=1.5; λ<0.3495/0.2615/0.2313 for pole above 10/100 M_GUT / M_Pl | Sec. 229 |
| Perturbativity excludes the negative-mass T₀ island for all A; singlet mass parameter m_S ≥ 0.449 M_GUT (log label `mZ'` is the singlet scalar mass, not a gauge boson) | Secs. 230–231 |
| Dim-8 lifting operator S² tr(Φ⁶): relative correction (M_GUT/M*)⁶ = 1.9×10⁻⁷ at M*=2.622×10¹⁷ GeV | Sec. 225 |
| Conservative dim-5 proton decay: M_S ≳ 0.77–4.8×10³ TeV; tanβ≳20 needed to exclude M_S=100 TeV | Sec. 223 |

Numbers quoted from the literature (experimental bounds, Landau-pole inputs) are **not** recomputed here; the suite covers the model-internal claims listed above.

## Layout

```text
v1/
├── code/verify_routeA.py            # full audit (34,764 lines, pure stdlib)
├── logs/
│   ├── routeA_verification_output.txt   # archived full output (2418 PASS / 0 FAIL)
│   ├── verification_summary.txt         # final counters
│   ├── audit_statistics.json            # machine-readable workload stats
│   └── routeA_rerun_stdout/stderr.log   # clean-room re-run logs
├── figures/                         # Letter Fig. 1 (2D joint squeeze) + Figs. S1–S6
├── scripts/
│   ├── check_PLB_package.py         # static consistency checks of the submission package
│   ├── md_to_tex_supplement.py      # Supplement Markdown → LaTeX converter
│   ├── make_routeA_figures.py       # supplementary figures (matplotlib/numpy)
│   ├── make_PLB_obstruction_map.py  # legacy obstruction map
│   ├── build_verification_atlas.py  # atlas / CSV / code index / stats
│   ├── run_verify.ps1               # PowerShell re-run helper
│   └── requirements-figures.txt     # only for figure regeneration
└── reports/                         # stage reports and change log
```

## Reproduce

Python ≥ 3.12, no third-party packages for the audit itself:

```bash
cd code
python verify_routeA.py
```

The archived log was produced on Python 3.13 and is reproduced byte-for-byte on Python 3.12.10. On Python 3.14.x, machine-precision float tails (1e-15–1e-11) differ in ~104 lines and one over-tight absolute tolerance on an uncited near-zero neutrino mass can trip; every quoted headline number is identical across versions.

Figures (optional): `pip install -r scripts/requirements-figures.txt`, then `python scripts/make_routeA_figures.py`.

## Scope

This is a conditional audit of one minimal completion, not a no-go for all orbifold GUTs. The continuous Wilson-line argument (Supplement S11 of the paper) is group-theoretic and is not a numerical scan in this suite.