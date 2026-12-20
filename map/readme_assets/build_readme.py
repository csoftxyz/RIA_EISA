#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build readme.html — an illustrated guide to the Newton submission package."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "readme.html"

PROGRAMS = [
    dict(n=1, f="sm_common.py", kind="shared kernel", title="The common coordinate system",
         summary="One source of truth for PDG inputs, GUT-normalised gauge couplings, the one- and two-loop beta matrices, the DOP853 integrator, loggers and JSON writers.",
         inp="PDG 2024 central values: M_Z, α⁻¹(M_Z), sin²θ_MS, α_s(M_Z), m_t",
         method="u_i = 1/α_i; du/dt = −b_i/(2π) − Σ_j B_ij/(8π²u_j); solve_ivp(DOP853, rtol 1e−11)",
         out="imported constants + helpers; no standalone log",
         checks="B₃₃ = −26 reproduces β₁(n_f=6) = 26; standard MS-bar convention",
         key="11 scripts import it"),
    dict(n=2, f="verify_running.py", kind="verification", title="SM running, loop by loop",
         summary="Compares one- and two-loop trajectories up to 10¹⁹ GeV, tests a wrong-flavour count, locates the U(1) Landau pole and propagates the α_s input error.",
         inp="common kernel inputs; μ ∈ [1 TeV, 10¹⁹ GeV]",
         method="two solve_ivp runs + analytic one-loop flavour mismatch + finite input shifts",
         out="outputs/running_results.json, outputs/sm_running_table.md",
         checks="C1–C5; max |2ℓ−1ℓ| = 1.147% ≤ 1.2%",
         key="max 1.147%"),
    dict(n=3, f="verify_loops.py", kind="verification", title="The QCD loop ladder",
         summary="Runs α_s(n_f=5) with one, two and three loops in standard MS-bar and measures each successive step, with the corrected π normalisation documented in the source header.",
         inp="α_s(M_Z)=0.1180; β₀=23/3, β₁=116/3, β₂=180.907",
         method="du/dt = β₀/(2π) + β₁α/(8π²) + β₂α²/(32π³); DOP853",
         out="outputs/loops_results.json",
         checks="C6–C8; 1ℓ→2ℓ −1.027%, 2ℓ→3ℓ −0.039%, ratio 0.038",
         key="−1.027% / −0.039%"),
    dict(n=4, f="verify_frames.py", kind="verification", title="Frame conversions at fixed order",
         summary="Evaluates the published ratios between normalisations, schemes, flavour counts and truncation orders; each is a change of chart, not a new measurement.",
         inp="α(0), α(M_Z), sin²θ in two schemes, pole and MS-bar top mass, Λ⁽⁵⁾",
         method="explicit ratios + one-loop pole/MS conversion at μ = m_t",
         out="outputs/frames_results.json",
         checks="C9–C14; 7.12%, 6.20%, 3.66%; Λ factor ×2.39",
         key="7.1 / 6.2 / 3.7%"),
    dict(n=5, f="verify_invariants.py", kind="verification", title="What survives a reparametrisation",
         summary="Tests the geometric invariant-first claim: one-loop trajectories are exact circles in the complex α plane, residues survive random Möbius maps, and truncated series manufacture spurious zeros.",
         inp="complex scale t = τ + iφ; algebraic beta model with roots 1, ω, ω²",
         method="analytic circle test, solve_ivp on complexified RGE, sympy series inversion",
         out="outputs/invariants_results.json",
         checks="C15–C20; circle residual ≤2.6e−18, 2ℓ wobble 2.28%, residue drift ≤1.7e−9",
         key="2.28% wobble"),
    dict(n=6, f="verify_scale_variation.py", kind="verification", title="When a scale band misses the point",
         summary="A toy threshold model makes the central methodological point transparent: a one-loop matching-scale band is independent of the unknown two-loop matching constant.",
         inp="toy α₆(1 TeV)=0.080, b₅=23/3, b₆=7, C₂ sweep 0.05–1.0",
         method="one-loop analytic running + toy O(α²) matching at μ_m ∈ [μ_c/2, 2μ_c]",
         out="outputs/scale_variation_results.json",
         checks="C21–C22b; band 1.548% vs shift 5.285%; crossover C₂* = 0.148",
         key="C₂* = 0.148"),
    dict(n=7, f="verify_error_budget.py", kind="verification", title="Errors with their hats on",
         summary="Propagates representative input uncertainties for every quoted number and keeps truncation/order uncertainty in a separate column, never folded into the statistical error.",
         inp="α_s ±0.0009, α⁻¹(M_Z) ±0.008, sin²θ ±4e−5, m_t, Λ, CDF inputs",
         method="central finite differences + quadrature; re-runs the SM and QCD shifts",
         out="outputs/error_budget.json",
         checks="C23–C24; SM loop shift input-sensitivity < 0.01 percentage point",
         key="< 0.01 pp"),
    dict(n=8, f="verify_residue_convergence.py", kind="verification", title="Stable physics, moving artifacts",
         summary="Uses 50-digit mpmath roots to show that residues of a truncated beta series converge geometrically once the truncation reaches inside the analyticity disk, while the finite-root count keeps growing.",
         inp="β(g) = (g³−1)/(1+0.2g), pole at g = −5, N = 4…18",
         method="sympy Taylor series + mpmath.polyroots + derivative-based residues",
         out="outputs/residue_convergence.json, figures/fig5_residue_convergence.{png,pdf}",
         checks="C25–C26; error 4.7e−2 → 3.8e−11; 3 physical roots at every N",
         key="4.7e−2 → 3.8e−11"),
    dict(n=9, f="verify_qcd_threshold.py", kind="verification", title="The toy structure in real QCD",
         summary="Repeats the scale-band audit at the top threshold using the known two-loop decoupling constant 7/72, and reports honestly that in real QCD the band is ~138× larger than the constant shift.",
         inp="μ_c = m_t(m_t) = 162.5 GeV; CKS 1998 decoupling relation at x = 0",
         method="two-loop running n_f=5, one-loop continuity matching over μ_c/2…2μ_c",
         out="outputs/qcd_threshold_results.json",
         checks="C27–C27b; δ_const = −0.0116%, band 1.607%, linearity in κ exact",
         key="band / constant ≈ 138×"),
    dict(n=10, f="verify_closed_form.py", kind="verification", title="An analytic shortcut, checked",
         summary="Confirms that the closed-form two-loop approximation documented in Document S1 stays within its claimed 0.012% accuracy over the whole 10¹⁹ GeV shape-test range.",
         inp="u_i(0), s_i = −b_i/(2π), B₂L matrix; t up to 39.236",
         method="integrate the two-loop term along the one-loop trajectory; compare to solve_ivp",
         out="outputs/closed_form_results.json",
         checks="C28; max relative error 1.1477e−4",
         key="≤ 0.0115%"),
    dict(n=11, f="verify_mw_budget.py", kind="verification", title="A real dispute, decomposed",
         summary="Applies the audit to the CDF II W-mass excess with a published parametrization: documented input and truncation widths, pull z, mismatch index M, and two clearly labelled pedagogical counterfactuals in Remark S1.",
         inp="Awramik et al. PRD 69 (2004) eqs. (6)–(10); CDF II 80.4335 ± 0.0094 GeV",
         method="central finite differences, quadrature, z = Δ/E_doc, M = max(0, 1−1/z)",
         out="outputs/mw_budget_results.json",
         checks="C29; gap 78.111 MeV, documented 5.45 MeV, z 7.19/6.66, M 0.86/0.85",
         key="z = 7.19, M = 0.86"),
    dict(n=12, f="verify_alignment.py", kind="verification", title="The alignment ledger",
         summary="Builds four α_s ledgers and a fifth W-mass ledger from published central values alone, then quantifies the apparent gap, the documented width, the pull and the bounded mismatch index.",
         inp="LEP thrust, ALEPH τ, FLAG lattice, PDG world average, C29 output",
         method="published-value regression; E_doc² = σ_A² + σ_B² − 2Cov; M = max(0,1−1/z)",
         out="outputs/alignment_results.json",
         checks="C30; thrust envelope 9.3%, τ 6.3%, thrust–lattice z 3.60, M 0.72",
         key="M = 0.72 / 0.86"),
    dict(n=13, f="make_figures.py", kind="figure", title="The four paper figures",
         summary="Turns the verified ODE solution into the four 2D figures used in the manuscript, with embedded fonts and matching PNG/PDF outputs.",
         inp="sm_common kernel; loops_results.json",
         method="solve_ivp → matplotlib 2D plots",
         out="figures/fig1…fig4.{png,pdf}",
         checks="same numbers as C1–C3 and the loop ladder",
         key="fig1 – fig4"),
    dict(n=14, f="make_figures_3d.py", kind="figure", title="Three-dimensional companions",
         summary="Renders the 3D frame landscape, the stacked complex-scale running surfaces, the truncation-zero constellation and the two-panel graphical abstract.",
         inp="same verified data as the 2D figures; sympy roots",
         method="mpl_toolkits.mplot3d surface, bar3d and composite panels",
         out="figures/fig3_frames_3d, fig4_running_3d, fig5_zeros_3d, graphical_abstract",
         checks="identical quantitative content to 2D versions; Figure S1 in the paper",
         key="3 + 1 panels"),
    dict(n=15, f="make_hero_figure.py", kind="figure", title="The editorial summary figure",
         summary="Draws one schematic terrain under three frame maps with a gold invariant trajectory and fixed-point beacons, followed by the five-step audit protocol. Explicitly labelled as conceptual.",
         inp="schematic coordinates; no fitted data",
         method="3D terrain + 2D map panels + protocol flowchart",
         out="figures/fig6_audit_atlas.{png,pdf}",
         checks="caption states the terrain and trajectory are schematic",
         key="fig6_audit_atlas"),
    dict(n=16, f="make_alignment_figures.py", kind="figure", title="Four impact panels",
         summary="Produces the published-value impact figure, the operational decision tree, the residual-anatomy comparison and the three-step mismatch-index definition figure.",
         inp="alignment_results.json; mw_budget_results.json",
         method="matplotlib bar charts, flowcharts, anatomy and bounded M(z) curve",
         out="figures/fig7…fig10.{png,pdf}",
         checks="all values verified by C30; no refit",
         key="fig7 – fig10"),
    dict(n=17, f="run_all.sh", kind="pipeline", title="One command, whole package",
         summary="Clears old logs, runs eleven verification programs and four figure programs in order, tees every run to a log and stops at the first failed assertion.",
         inp="bash; Python 3 with numpy, scipy, sympy, mpmath, matplotlib",
         method="set -euo pipefail; python3 script | tee logs/<name>.stdout.log",
         out="refreshed outputs/, logs/, figures/; prints ALL OK",
         checks="full run logged 23:22:32 → 23:23:07 (+08:00)",
         key="15 programs · ~35 s"),
]

TREE = [
    ("paper_newton.tex / .pdf", "Manuscript", "34-page Newton-format article; 33 references; Methods, tables and supplementary figure notes inline."),
    ("README.md / VERIFICATION.md", "Claim ledger", "README.md lists the headline numbers and scope; VERIFICATION.md maps every ID C1–C30 to script, log and measured value."),
    ("A-analytic-continuation.md", "Document S1", "Derivation of the closed-form two-loop approximation verified by C28."),
    ("graphical_abstract_caption.txt", "Caption", "Two-panel caption for the graphical abstract."),
    ("code/", "17 programs", "11 verification scripts, 4 figure scripts, one shared module (sm_common.py) and run_all.sh. Every verifier ends with assertions."),
    ("outputs/", "12 machine-readable files", "11 JSON result files plus sm_running_table.md. These are the numbers read by the figures and by this atlas."),
    ("logs/", "run_all.log + 30 run logs", "One log and one stdout transcript per program; run_all.log records the start and end of the complete cascade."),
    ("figures/", "14 figures × 2 formats", "fig1–fig10, three 3D companions, the hero atlas and the graphical abstract, each as PNG and vector PDF."),
    ("newton_package.zip", "Submission snapshot", "An archived copy of the package. Check its timestamp against the working directory before uploading."),
    ("readme.html / readme.pdf", "This atlas", "Graphical guide to the directory and to every program; print-ready PDF generated from the same source."),
    ("coverletter_readme.txt", "Cover letter", "Standalone Newton cover letter, ready to paste into the submission form."),
    ("Declaration of Interest Statement.txt", "Journal form", "Signed no-competing-interests statement for the corresponding author and co-authors."),
    ("readme_assets/", "Atlas source", "make_readme_figures.py and build_readme.py regenerate the 17 program panels and this HTML from outputs/*.json."),
]

CSS = r"""
:root{--bg:#f6f4ef;--card:#fffdf8;--ink:#12243c;--muted:#5d6e86;--line:#ded9ce;
--blue:#2a5e96;--gold:#ac7d29;--teal:#207d74;--coral:#c05848;--dark:#0a1728;--dark2:#152b45;
--shadow:0 18px 44px -28px rgba(18,36,60,.55)}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,"Segoe UI",-apple-system,"Helvetica Neue",Arial,sans-serif;font-size:15px;line-height:1.62;-webkit-font-smoothing:antialiased}
h1,h2,h3,h4{font-family:Georgia,"Times New Roman",serif;font-weight:600;letter-spacing:-.012em}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
code,.mono{font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
.progress{position:fixed;top:0;left:0;height:3px;width:0;background:linear-gradient(90deg,var(--gold),var(--teal));z-index:99}
nav{position:sticky;top:0;z-index:50;backdrop-filter:blur(14px);background:rgba(246,244,239,.92);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:24px;padding:11px clamp(20px,5vw,68px);font-size:11px;letter-spacing:.11em;text-transform:uppercase}
nav .brand{font:600 15px/1 Georgia,serif;letter-spacing:0;text-transform:none;color:var(--ink)}
nav .brand i{font-style:italic;color:var(--gold)}
nav .links{margin-left:auto;display:flex;gap:20px;flex-wrap:wrap}
nav a{color:var(--muted);font-size:10.5px}nav a:hover{color:var(--blue)}
.hero{position:relative;overflow:hidden;background:radial-gradient(1100px 620px at 78% -12%,#203c60 0%,transparent 66%),linear-gradient(155deg,#081525,#122942);color:#eef4fb;padding:68px clamp(20px,5vw,68px) 40px}
.hero:after{content:"";position:absolute;inset:0;pointer-events:none;opacity:.25;background-image:linear-gradient(rgba(255,255,255,.14) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.14) 1px,transparent 1px);background-size:58px 58px;mask-image:linear-gradient(to bottom,#000,transparent 94%)}
.hero-grid{position:relative;z-index:2;max-width:1440px;margin:auto;display:grid;grid-template-columns:minmax(0,1.08fr) minmax(340px,.92fr);gap:clamp(26px,5vw,72px);align-items:center}
.eyebrow{font-size:10.5px;letter-spacing:.26em;text-transform:uppercase;color:#e7bd72;font-weight:700;margin-bottom:18px}
h1{font-size:clamp(36px,4.9vw,68px);line-height:1.04;margin:0 0 14px;color:#f8f5ed}
h1 em{font-style:italic;color:#e9bd73}
.sub{font-family:Georgia,serif;font-size:clamp(17px,1.9vw,23px);color:#cddbf0;margin:0 0 16px}
.lede{max-width:690px;color:#a9bcd5;font-size:14px;margin:0 0 22px}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{border:1px solid rgba(255,255,255,.2);border-radius:100px;padding:5px 13px;color:#dce7f5;font-size:10.5px;letter-spacing:.05em}
.hero-art{background:linear-gradient(158deg,rgba(11,26,45,.96),rgba(24,48,76,.92));border:1px solid rgba(255,255,255,.13);box-shadow:0 26px 64px -30px #000;padding:10px}
.hero-art svg{display:block;width:100%;height:auto}
.hero-art p{margin:4px 4px 2px;font-size:10.5px;color:#9db2cd;text-align:center;letter-spacing:.04em}
.stats{position:relative;z-index:2;max-width:1440px;margin:44px auto 0;display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.12)}
.stat{background:rgba(10,23,40,.66);padding:17px 16px}.stat b{display:block;font:600 31px/1 Georgia,serif;color:#f0d9a8}.stat span{display:block;margin-top:7px;font-size:9.5px;letter-spacing:.14em;text-transform:uppercase;color:#9db0c9}
main{max-width:1440px;margin:auto;padding:0 clamp(20px,5vw,68px) 84px}
section{padding:66px 0 6px;scroll-margin-top:58px}
.sec-head{display:flex;align-items:flex-end;gap:18px;border-bottom:1px solid var(--line);padding-bottom:14px;margin-bottom:28px}
.sec-head .k{font:700 10.5px/1 Consolas,monospace;letter-spacing:.2em;color:var(--gold);padding-bottom:7px}
h2{font-size:clamp(25px,3vw,39px);margin:0;line-height:1.16}
.sec-head p{margin:0 0 3px auto;max-width:430px;color:var(--muted);font-size:12.5px}
.lead{max-width:960px;font-size:16px;color:#35445c;margin:0 0 26px}
.lead strong{color:var(--ink)}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:17px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:23px;box-shadow:var(--shadow)}
.tile .tag{font:700 10px/1 Consolas,monospace;letter-spacing:.16em;text-transform:uppercase;color:var(--gold)}
.tile h3{font-size:19px;margin:10px 0 8px}.tile p{margin:0;color:#4b5b72;font-size:13.5px}
.tree{background:var(--dark);border-radius:14px;padding:20px 22px;box-shadow:var(--shadow)}
.tree-row{display:grid;grid-template-columns:minmax(190px,.36fr) minmax(130px,.2fr) 1fr;gap:14px;padding:11px 6px;border-bottom:1px solid rgba(255,255,255,.07);font-size:12.5px}
.tree-row:last-child{border-bottom:0}.tree-row code{color:#f0cf91;font-size:12px}
.tree-row .role{color:#7fc4bd;font-size:11px;letter-spacing:.05em}.tree-row .desc{color:#b5c7dc}
.tree-head{color:#6f88a8;font:700 10px Consolas,monospace;letter-spacing:.18em;text-transform:uppercase;padding:4px 6px 10px}
.flow{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;box-shadow:var(--shadow)}
.flow svg{width:100%;height:auto;display:block}
.atlas{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.prog{background:var(--dark);border:1px solid rgba(255,255,255,.08);border-radius:14px;overflow:hidden;box-shadow:0 22px 46px -30px #0a1728}
.prog img{display:block;width:100%;height:auto;background:#07111f;border-bottom:1px solid rgba(255,255,255,.09)}
.prog-body{padding:18px 20px 20px}
.prog-top{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.prog-num{font:700 10.5px Consolas,monospace;color:#e9bd73;border:1px solid rgba(233,189,115,.35);border-radius:4px;padding:2px 7px}
.prog-file{font:600 14px Consolas,monospace;color:#eef4fb;word-break:break-all}
.chip{font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;color:#17324f;background:#8fc9c2;border-radius:100px;padding:2px 9px;margin-left:auto}
.chip.verify{background:#9dbfe8}.chip.figure{background:#f0cd93}.chip.pipeline{background:#c6a9e8}.chip.kernel{background:#a8d7b8}
.prog h3{color:#f4f7fb;font-size:18px;margin:6px 0 7px}
.prog p{color:#b4c6dd;font-size:12.8px;margin:0 0 12px}
.rows{display:grid;gap:6px;margin:0 0 12px}
.row{display:grid;grid-template-columns:64px 1fr;gap:10px;font-size:11.6px;line-height:1.5}
.row b{color:#84a6cc;font:700 9.5px Consolas,monospace;letter-spacing:.1em;text-transform:uppercase;padding-top:2px}
.row span{color:#c7d6e8}
.prog-key{border-top:1px solid rgba(255,255,255,.1);padding-top:10px;color:#efc47c;font:600 12px Georgia,serif}
.tablewrap{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:13px;box-shadow:var(--shadow)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:11px 14px;border-bottom:1px solid var(--line)}th{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);background:#f1efe8}td code{color:var(--blue)}tr:last-child td{border-bottom:0}
.cmd{background:var(--dark);color:#dbe7f5;border-radius:12px;padding:18px 20px;font:12.5px/1.9 Consolas,monospace;overflow:auto}
.cmd .c{color:#7f9dbd}.cmd .k{color:#eec385}
.note{border-left:3px solid var(--gold);background:#fbf7ed;padding:14px 18px;border-radius:0 10px 10px 0;color:#4a4536;font-size:13.5px;margin-top:18px}
.checks{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.check{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;font-size:13px;color:#42536b}
.check b{display:block;color:var(--teal);font-size:12px;margin-bottom:4px}
footer{border-top:1px solid var(--line);margin-top:64px;padding:26px 0 0;color:var(--muted);font-size:12px;display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}
@media(max-width:1080px){.hero-grid{grid-template-columns:1fr}.hero-art{max-width:680px}.atlas{grid-template-columns:1fr}.grid3{grid-template-columns:1fr}.stats{grid-template-columns:repeat(3,1fr)}.tree-row{grid-template-columns:1fr}.checks{grid-template-columns:1fr}}
@media print{
 @page{size:A4;margin:12mm}
 *{-webkit-print-color-adjust:exact;print-color-adjust:exact}
 body{background:#fff;font-size:10.5pt}
 nav,.progress{display:none!important}
 .hero{padding:22px 24px}.hero-grid{grid-template-columns:1.1fr .9fr}h1{font-size:30pt}
 .hero-art{max-width:330px}.stats{margin-top:16px}.stat{padding:10px}.stat b{font-size:20pt}
 section{padding:22px 0 0;break-inside:auto}
 .sec-head{break-after:avoid}.atlas{grid-template-columns:1fr;gap:12px}
 .prog{break-inside:avoid;page-break-inside:avoid;border:1px solid #ccd6e2}
 .prog img{width:100%;max-height:88mm;object-fit:contain}
 .tile,.tree,.flow,.tablewrap,.cmd,.note{break-inside:avoid}
 .tree-row{padding:7px 4px}
 main{padding:0 6mm 30px}
 footer{margin-top:20px}
}
"""


def svg_hero():
    return """<svg viewBox="0 0 520 320" role="img" aria-label="Isometric map audit illustration">
<defs><linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#2a5e96"/><stop offset="1" stop-color="#16334f"/></linearGradient>
<linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#e9bd73"/><stop offset="1" stop-color="#ad7b2d"/></linearGradient></defs>
<g opacity=".9"><path d="M60 205 L258 108 L458 205 L258 302 Z" fill="url(#g1)" opacity=".33" stroke="#6d9bc9" stroke-width="1.2"/>
<path d="M60 205 L258 108 L458 205" fill="none" stroke="#a9c9e8" stroke-width="1.4"/>
<path d="M60 205 L258 302 L458 205" fill="none" stroke="#426b98" stroke-width="1"/>
<path d="M130 205 L258 143 L388 205 L258 267 Z" fill="#1e4269" opacity=".6" stroke="#7fa8d0" stroke-width="1"/>
<path d="M190 205 L258 171 L328 205 L258 239 Z" fill="#24507b" opacity=".7" stroke="#9ec2e6" stroke-width="1"/></g>
<path d="M92 224 C130 176 166 258 210 205 C246 161 274 238 312 191 C350 145 396 202 430 176" fill="none" stroke="url(#g2)" stroke-width="4" stroke-linecap="round"/>
<circle cx="92" cy="224" r="5" fill="#f2d29a"/><circle cx="210" cy="205" r="5" fill="#f2d29a"/><circle cx="312" cy="191" r="5" fill="#f2d29a"/><circle cx="430" cy="176" r="5" fill="#f2d29a"/>
<g fill="#8fd6ca"><circle cx="258" cy="143" r="6"/><circle cx="130" cy="205" r="6"/><circle cx="388" cy="205" r="6"/></g>
<g font-family="Consolas,monospace" font-size="11" fill="#c8d9ee"><text x="36" y="46">F1  normalisation</text><text x="36" y="66">F2  scale + scheme</text><text x="36" y="86">F5  flavour threshold</text><text x="36" y="106">F7  truncation order</text></g>
<g font-family="Georgia,serif" font-size="13" fill="#efc983"><text x="356" y="58">invariant spine</text><text x="356" y="76">survives every map</text></g>
<path d="M330 64 L424 170" fill="none" stroke="#e9bd73" stroke-width="1" stroke-dasharray="4 4" opacity=".8"/>
</svg>"""


def svg_flow():
    boxes = [("PDG inputs", 12), ("sm_common.py", 150), ("11 verifiers", 290),
             ("outputs/*.json", 430), ("4 figure programs", 570), ("paper + atlas", 710)]
    parts = ['<svg viewBox="0 0 900 150" role="img" aria-label="Package data flow">']
    for label, x in boxes:
        parts.append(f'<rect x="{x}" y="46" rx="9" ry="9" width="118" height="52" fill="#fffdf8" stroke="#cdbfa4"/>')
        parts.append(f'<text x="{x+59}" y="78" text-anchor="middle" font-family="Consolas,monospace" font-size="11" fill="#17304d">{label}</text>')
    for x in [130, 268, 408, 548, 688]:
        parts.append(f'<path d="M{x} 72 L{x+18} 72" stroke="#ac7d29" stroke-width="2"/>')
        parts.append(f'<path d="M{x+14} 68 L{x+19} 72 L{x+14} 76" fill="none" stroke="#ac7d29" stroke-width="2"/>')
    parts.append('<text x="12" y="30" font-family="Georgia,serif" font-size="14" fill="#7c5c22">One convention in → asserted numbers → figures → manuscript</text>')
    parts.append('<text x="12" y="126" font-family="Consolas,monospace" font-size="10.5" fill="#667b94">logs/ records every run; readme_assets/ reads outputs/*.json to draw this atlas</text>')
    parts.append('</svg>')
    return "".join(parts)


def card(p):
    cls = {"verification": "verify", "figure": "figure", "pipeline": "pipeline", "shared kernel": "kernel"}[p["kind"]]
    return f"""<article class="prog">
<img src="readme_assets/program_{p['n']:02d}.png" alt="3D visualization of {p['f']}" loading="lazy">
<div class="prog-body">
<div class="prog-top"><span class="prog-num">{p['n']:02d}</span><span class="prog-file">{p['f']}</span><span class="chip {cls}">{p['kind']}</span></div>
<h3>{p['title']}</h3><p>{p['summary']}</p>
<div class="rows">
<div class="row"><b>Input</b><span>{p['inp']}</span></div>
<div class="row"><b>Method</b><span>{p['method']}</span></div>
<div class="row"><b>Output</b><span>{p['out']}</span></div>
<div class="row"><b>Checks</b><span>{p['checks']}</span></div>
</div><div class="prog-key">◆ {p['key']}</div></div></article>"""


rows = "".join(
    f'<div class="tree-row"><code>{a}</code><span class="role">{b}</span><span class="desc">{c}</span></div>'
    for a, b, c in TREE)
atlas = "\n".join(card(p) for p in PROGRAMS)

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reproducibility Atlas — When 1% Is Just a Different Map</title>
<style>{CSS}</style></head><body>
<div class="progress" id="progress"></div>
<nav><span class="brand">Frame Audit <i>/</i> Atlas</span><span class="links">
<a href="#why">Why</a><a href="#folder">Folder</a><a href="#flow">Data flow</a><a href="#atlas">Code atlas</a><a href="#numbers">Numbers</a><a href="#reproduce">Reproduce</a><a href="#editors">Editors</a></span></nav>
<header class="hero"><div class="hero-grid"><div>
<div class="eyebrow">Reproducibility atlas · ancillary guide · 20 December 2026</div>
<h1>When <em>1%</em> is just<br>a different map.</h1>
<p class="sub">Separating physics from convention in precision particle physics</p>
<p class="lede">This package does not ask the reader to trust a narrative. It supplies the constants, the equations, the assertions, the logs and the figures — and one command that rebuilds all of them. Every program in the submission has its own 3D portrait below.</p>
<div class="pills"><span class="pill">Yuxuan Zhang · Weitong Hu · Wei Zhang</span><span class="pill">Newton submission</span><span class="pill">34 checks · 17 programs · 14 figures</span></div>
</div><div class="hero-art">{svg_hero()}<p>One terrain, four coordinate charts, one invariant spine.</p></div></div>
<div class="stats"><div class="stat"><b>34</b><span>verified checks</span></div><div class="stat"><b>17</b><span>programs visualised</span></div><div class="stat"><b>11</b><span>verification scripts</span></div><div class="stat"><b>14</b><span>figures, 2 formats</span></div><div class="stat"><b>~35 s</b><span>full rebuild</span></div></div>
</header>
<main>
<section id="why"><div class="sec-head"><span class="k">01</span><h2>Why a map audit needs an atlas</h2><p>A guide for editors and referees who want to locate a claim, not re-derive the paper.</p></div>
<p class="lead">At the per-mille frontier, differences between <strong>published analyses of the same data</strong> can exceed the difference between competing physical hypotheses. The paper proposes a practical discipline: convert or match first, compare second, and keep physical input, truncation order and coordinate choices in separate columns.</p>
<div class="grid3">
<div class="tile"><span class="tag">Principle</span><h3>Convert before you compare</h3><p>A scheme-dependent quantity is a legitimate prediction when it is converted to the experimental convention and compared at the same order. The paper rejects the over-strong claim that only invariants may ever appear in a prediction column.</p></div>
<div class="tile"><span class="tag">Evidence</span><h3>Three real controversies</h3><p>LEP thrust extractions from identical data span 0.1135–0.1240 (9.3%); τ CIPT/FOPT differ by 6.3% at m_τ; the CDF II W-mass residual is 78.1 MeV. Each is treated with published numbers and no refit.</p></div>
<div class="tile"><span class="tag">Method</span><h3>An operational ledger</h3><p>Δ_app is the apparent gap, E_doc the documented width and M = max(0, 1 − 1/z) a bounded mismatch index. Δ and the pull z are always reported beside M; the index never replaces the measurement.</p></div>
</div></section>

<section id="folder"><div class="sec-head"><span class="k">02</span><h2>What is in the submission folder</h2><p>Every top-level item, what it contains and why it is there.</p></div>
<div class="tree"><div class="tree-head"><span>Path</span><span>Role</span><span>What a reviewer will find</span></div>{rows}</div>
<div class="note"><strong>Integrity note.</strong> <code>newton_package.zip</code> was refreshed together with this atlas: it contains the same manuscript, logs, figures, readme and cover letter as the working directory. If you edit any file afterwards, rebuild the archive before uploading.</div>
</section>

<section id="flow"><div class="sec-head"><span class="k">03</span><h2>One kernel, one data flow</h2><p>Numbers are computed once, asserted, serialised, then drawn.</p></div>
<div class="flow">{svg_flow()}</div>
<p class="lead" style="margin-top:20px">The shared module <code>sm_common.py</code> fixes the inputs and the RGE convention. Eleven verification programs re-derive the paper's claims and write machine-readable results. Four figure programs read those same results. Nothing in the figures is typed in by hand, and every verifier fails loudly if a tolerance is violated.</p>
</section>

<section id="atlas"><div class="sec-head"><span class="k">04</span><h2>Every program, in three dimensions</h2><p>Seventeen portraits generated from the package's own verified outputs.</p></div>
<p class="lead">Each panel below is a 3D rendering of what the corresponding program actually computes. Titles, callouts and footers are drawn from <code>outputs/*.json</code>; the panels are explanatory, not additional evidence. The source that builds them ships in <code>readme_assets/</code>.</p>
<div class="atlas">{atlas}</div></section>

<section id="numbers"><div class="sec-head"><span class="k">05</span><h2>Numbers a referee can check in seconds</h2><p>Internal-consistency checks with stated tolerances — not experimental tests.</p></div>
<div class="tablewrap"><table><thead><tr><th>ID</th><th>Quantity</th><th>Verified value</th><th>Program</th></tr></thead><tbody>
<tr><td>C1</td><td>SM 1ℓ→2ℓ maximum shift (n_f = 6 shape test)</td><td><b>1.147%</b> ≤ 1.2%</td><td><code>verify_running.py</code></td></tr>
<tr><td>C6–C8</td><td>QCD 1ℓ→2ℓ / 2ℓ→3ℓ at 1 TeV; per-order ratio</td><td><b>−1.027% / −0.039%</b>; 0.038 ≈ α/π</td><td><code>verify_loops.py</code></td></tr>
<tr><td>C15–C17</td><td>One-loop circle residual; 2ℓ radius wobble; Möbius residue drift</td><td><b>≤2.6e−18</b>; 2.28%; ≤1.7e−9</td><td><code>verify_invariants.py</code></td></tr>
<tr><td>C27</td><td>Real QCD decoupling constant at the top threshold</td><td><b>−0.0116%</b>; band 1.607%</td><td><code>verify_qcd_threshold.py</code></td></tr>
<tr><td>C28</td><td>Closed-form two-loop approximation accuracy</td><td><b>≤0.0115%</b> to 10¹⁹ GeV</td><td><code>verify_closed_form.py</code></td></tr>
<tr><td>C29</td><td>CDF II W-mass gap; documented SM width; pull and index</td><td><b>78.1 MeV</b>; 5.45 MeV; z 7.19; M 0.86</td><td><code>verify_mw_budget.py</code></td></tr>
<tr><td>C30</td><td>Same-data thrust / τ spreads; thrust–lattice mismatch</td><td><b>9.3% / 6.3%</b>; z 3.60, M 0.72</td><td><code>verify_alignment.py</code></td></tr>
</tbody></table></div>
<div class="note"><strong>Scope, stated plainly.</strong> No new physics result and no new multi-loop calculation are claimed. The SM two-loop table is a fixed-flavour shape test; the threshold example is a toy; C27/C27b repeat its structure in real QCD with the published decoupling constant. The checks are internal consistency and regression checks, not experimental tests of the Standard Model.</div>
</section>

<section id="reproduce"><div class="sec-head"><span class="k">06</span><h2>One command rebuilds the paper</h2><p>Deterministic, logged, with assertions at every step.</p></div>
<div class="cmd"><span class="c"># from the submission folder</span><br>
<span class="k">cd</span> code &amp;&amp; bash run_all.sh<br><br>
<span class="c"># Python 3.12+ with numpy, scipy, sympy, mpmath, matplotlib</span><br>
<span class="c"># set -euo pipefail : first failed assertion stops the cascade</span><br>
<span class="c"># 11 verification programs → outputs/*.json + logs/*.stdout.log</span><br>
<span class="c"># 4 figure programs → figures/*.png and *.pdf</span><br>
<span class="c"># successful run ends with: ALL OK</span></div>
<p class="lead" style="margin-top:20px">The committed run log records a complete pass from <code>23:22:32+08:00</code> to <code>23:23:07+08:00</code>. To regenerate this graphical atlas itself, run <code>python readme_assets/make_readme_figures.py</code> and then <code>python readme_assets/build_readme.py</code>.</p>
</section>

<section id="editors"><div class="sec-head"><span class="k">07</span><h2>Built for editorial scrutiny</h2><p>Four things a referee can verify without asking the authors.</p></div>
<div class="checks">
<div class="check"><b>Ready on arrival</b>Figures, logs, JSON results and documented conventions ship together; no hidden data request.</div>
<div class="check"><b>No hidden fit</b>The alignment and W-mass ledgers use published central values and quoted errors; the script contains no fit parameters.</div>
<div class="check"><b>One convention everywhere</b>The corrected MS-bar π factors are stated in VERIFICATION.md and used consistently in every QCD script.</div>
<div class="check"><b>Honest boundaries</b>Truncation errors are separate from input errors; the wrong-frame −59 MeV insertion is labelled a teaching counterfactual, not a budget row.</div>
</div>
<div class="note"><strong>Reproduce this document.</strong> <code>readme.html</code> and <code>readme.pdf</code> come from one source; the PDF is the print stylesheet of the same file. The companion <code>coverletter_readme.txt</code> is a standalone letter for the Newton submission form.</div>
</section>
<footer><span>Frame audit · reproducibility atlas · generated from outputs/*.json</span><span>When 1% Is Just a Different Map — Zhang, Hu &amp; Zhang</span></footer>
</main>
<script>document.addEventListener('scroll',function(){{var h=document.documentElement;var p=h.scrollTop/(h.scrollHeight-h.clientHeight)*100;document.getElementById('progress').style.width=p+'%';}});</script>
</body></html>
"""
OUT.write_text(HTML, encoding="utf-8")
print("wrote", OUT, len(HTML), "chars")
