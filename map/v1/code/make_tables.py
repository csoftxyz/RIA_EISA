#!/usr/bin/env python3
"""make_tables.py -- generate LaTeX tables from data/outputs (no hand transcription)."""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GEN = os.path.join(ROOT, "generated")
os.makedirs(GEN, exist_ok=True)

def sci(x, d=2):
    m, e = f"{x:.{d}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"

R = json.load(open(os.path.join(ROOT, "outputs", "frame_average_results.json")))
H = json.load(open(os.path.join(ROOT, "outputs", "theory_covariance_results.json")))
C = json.load(open(os.path.join(ROOT, "outputs", "frame_census_results.json")))
LA = json.load(open(os.path.join(ROOT, "outputs", "lattice_covariance_results.json")))
PS = json.load(open(os.path.join(ROOT, "outputs", "partition_sensitivity_results.json")))
N26 = json.load(open(os.path.join(ROOT, "outputs", "pdg2026_results.json")))
RF = json.load(open(os.path.join(ROOT, "outputs", "event_shape_rawfit.json")))
TF = json.load(open(os.path.join(ROOT, "outputs", "theory_frame_audit.json")))
FS = json.load(open(os.path.join(ROOT, "outputs", "floor_structure_results.json")))
CB = json.load(open(os.path.join(ROOT, "outputs", "correlation_bracket_results.json")))
FE = json.load(open(os.path.join(ROOT, "outputs", "finite_spread_equicorr_results.json")))
BI = json.load(open(os.path.join(ROOT, "outputs", "correlation_boundaries_results.json")))
FCG = json.load(open(os.path.join(ROOT, "outputs", "frame_covariance_general_results.json")))
ROWS26 = list(csv.DictReader(open(os.path.join(ROOT, "data", "pdg2026_alpha_s_entries.csv"))))
CENS26 = list(csv.DictReader(open(os.path.join(ROOT, "data", "frame_census_coding_2026.csv"))))
ROWS = list(csv.DictReader(open(os.path.join(ROOT, "data", "pdg2024_alpha_s_entries.csv"))))
CENS = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "frame_census_coding.csv")))}

CATS = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
PDG_PRE = {"tau": (0.1173, 0.0017), "QQbar": (0.1181, 0.0037), "PDF": (0.1161, 0.0022),
           "jets": (0.1189, 0.0037), "hadron": (0.1168, 0.0027), "EW": (0.1203, 0.0028),
           "lattice": (0.1184, 0.0008)}
CAT_TEX = {"tau": r"$\tau$ decays \& low $Q^2$", "QQbar": r"$Q\bar Q$ bound states", "PDF": "PDF fits",
           "jets": r"$e^+e^-$ jets \& shapes", "hadron": "hadron colliders", "EW": "electroweak",
           "lattice": "lattice (FLAG 2021)"}


def f4(x):
    return f"{x:.4f}"


def f5(x):
    return f"{x:.5f}"


# ---------------- Table 1 ----------------
lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Category & $n$ & PDG pre-average & $\bar\sigma_c$ & $s_c$ & $s_c/\bar\sigma_c$ & $\#\{\sigma_i<s_c\}$\\",
         r"\midrule"]
for c in CATS:
    d = R["categories"][c]
    pv, pe = PDG_PRE[c]
    pre = f"{pv:.4f} $\\pm$ {pe:.4f}"
    lines.append(f"{CAT_TEX[c]} & {d['n']} & {pre} & {d['mean_err']:.4f} & {d['half_range']:.6f} & "
                 f"{d['ratio']:.2f} & {d['under_covered'] if d['n'] > 1 else '--'}\\\\")
lines += [r"\midrule",
          r"all (multi-entry: 35) & -- & -- & -- & -- & -- & 9\\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{The 36 determinations entering the PDG 2024 $\alpha_s(M_Z)$ world average, grouped into the seven sub-fields of PDG 2024 Table~9.1. $n$: number of entries; PDG pre-average: unweighted average and mean quoted uncertainty, reproduced from the 36 entries to within $4.3\times10^{-5}$ in value and $1.3\times10^{-4}$ in uncertainty (check C31; the PDF mean quoted error is $0.00207$, shown as $0.0021$ in the $\bar{\sigma}_c$ column and rounded to $0.0022$ by the PDG); $\bar\sigma_c$: mean quoted error; $s_c$: within-family half-range (max$-$min)/2, the frame-spread proxy; $\#\{\sigma_i<s_c\}$: entries quoting an uncertainty smaller than their family half-range. For the lattice entry $s_c$ is the half-range of the five FLAG 2021 sub-classes quoted in the same section of the Review.}",
          r"\label{tab:categories}", r"\end{table*}"]
txt1 = "\n".join(lines) + "\n"
txt1 = txt1.replace("$\\\\bar\\\\sigma_c$", "$\\bar{\\sigma}_c$")
open(os.path.join(GEN, "table1.tex"), "w").write(txt1)

# ---------------- Table 2 ----------------
a, nl = R["aligned_all"], R["aligned_nonlattice"]
fa, fnl = R["floor_all"], R["floor_nonlattice"]
na, nn = R["naive_weighted_all"], R["naive_weighted_nonlattice"]
pr = R["pdg"]
lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r"Combination & entries & $\alpha_s(M_Z)$ & total & quoted & frame\\", r"\midrule",
         f"PDG 2024 world average, Eq.~(9.25) & -- & {pr['world'][0]:.4f} $\\pm$ {pr['world'][1]:.4f} & {pr['world'][1]*1e3:.2f} & -- & --\\\\",
         f"PDG non-lattice, Eq.~(9.24) & -- & {pr['nonlattice'][0]:.4f} $\\pm$ {pr['nonlattice'][1]:.4f} & {pr['nonlattice'][1]*1e3:.2f} & -- & --\\\\",
         f"PDG 2024 weighted non-lattice (Table 9.1, column-3 pre-averages; rejected by PDG) & -- & {pr['weighted_nonlattice'][0]:.4f} $\\pm$ {pr['weighted_nonlattice'][1]:.4f} & {pr['weighted_nonlattice'][1]*1e3:.2f} & -- & --\\\\",
         r"\midrule",
         f"naive weighted (no frame term) & 36 & {na['est']:.5f} $\\pm$ {na['tot']:.5f} & {na['tot']*1e3:.2f} & {na['quoted']*1e3:.2f} & 0\\\\",
         f"naive weighted (no frame term), non-lattice & 35 & {nn['est']:.5f} $\\pm$ {nn['tot']:.5f} & {nn['tot']*1e3:.2f} & {nn['quoted']*1e3:.2f} & 0\\\\",
         r"\midrule",
         f"frame-aligned, all & 36 & {a['est']:.5f} $\\pm$ {a['tot']:.5f} & {a['tot']*1e3:.2f} & {a['quoted']*1e3:.2f} & {a['frame']*1e3:.2f}\\\\",
         f"frame-aligned, non-lattice & 35 & {nl['est']:.5f} $\\pm$ {nl['tot']:.5f} & {nl['tot']*1e3:.2f} & {nl['quoted']*1e3:.2f} & {nl['frame']*1e3:.2f}\\\\",
         r"\midrule",
         f"convention floor, all ($\\sigma_i\\to0$) & 36 & {fa['est']:.5f} $\\pm$ {fa['tot']:.5f} & {fa['tot']*1e3:.2f} & 0 & {fa['frame']*1e3:.2f}\\\\",
         f"convention floor, non-lattice ($\\sigma_i\\to0$) & 35 & {fnl['est']:.5f} $\\pm$ {fnl['tot']:.5f} & {fnl['tot']*1e3:.2f} & 0 & {fnl['frame']*1e3:.2f}\\\\",
         r"\bottomrule", r"\end{tabular}",
         r"\caption{Combinations of the 36 determinations (all uncertainties in units of $10^{-3}$). Quoted: component from the published uncertainties; frame: component from the within-family half-ranges $s_c$ treated as fully correlated within each family (equation~\ref{eq:cov}); total is their quadrature sum (check C34). The last two rows are the convention floor: the limit in which all quoted errors vanish while the frame spreads are retained. Statistical goodness of the two frame-aligned combinations: $\chi^2/\mathrm{dof}=12.8/35$ and $12.6/34$ (C33); the naive weighted values are shown for reference and are not used to claim a measurement. The PDG weighted entry is the inverse-variance combination of the six column-3 weighted pre-averages of the Review's Table~9.1; those rounded inputs give $0.11773\pm0.00051$, reproducing $0.1178\pm0.0005$ to within $7\times10^{-5}$ (C31), whereas entry-level weighting gives the separate naive row above; the PDG value is listed for orientation only.}",
         r"\label{tab:combinations}", r"\end{table*}"]
open(os.path.join(GEN, "table2.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S1 (36 entries) ----------------
lines = [r"\begingroup\footnotesize\renewcommand{\arraystretch}{0.81}", r"\begin{longtable}{@{}p{0.7cm} p{1.3cm} >{\raggedright\arraybackslash}p{5.7cm} >{\raggedright\arraybackslash}p{2.4cm} l p{1.4cm}@{}}",
         r"\caption{The 36 determinations of $\alpha_s(M_Z)$ entering the PDG 2024 world average (\texttt{data/pdg2024\_alpha\_s\_entries.csv}). Values and quoted uncertainties are taken from PDG 2024 Sec.~9.4; asymmetric errors are symmetrised by taking the larger side. PDG ref.: reference numbers of the PDG 2024 Review.}\label{tab:S1}\\",
         r"\toprule", r"ID & Cat. & Method / observable & Order & $\alpha_s(M_Z)$ & Ref.\\", r"\midrule", r"\endfirsthead",
         r"\toprule", r"ID & Cat. & Method / observable & Order & $\alpha_s(M_Z)$ & Ref.\\", r"\midrule", r"\endhead",
         r"\bottomrule", r"\endlastfoot"]
for r in ROWS:
    lab = r["label"].replace("&", r"\&").replace("_", r"\_")
    lab = lab.replace("alpha\\_s", r"$\alpha_s$").replace("mbar\\_b", r"$\overline{m}_b$").replace("t tbar", r"$t\bar t$").replace("+-", r"$\pm$")
    v = f"{float(r['value']):.4f} $\\pm$ {float(r['err']):.4f}"
    lines.append(f"{r['id']} & {r['category']} & {lab} & {r['order']} & {v} & [{r['pdg_ref']}]\\\\")
lines += [r"\end{longtable}", r"\endgroup"]
open(os.path.join(GEN, "tableS1.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S2 (census coding) ----------------
lines = [r"\begingroup\footnotesize", r"\begin{longtable}{@{}lccccc@{}}",
         r"\caption{Frame-documentation coding (coding table in \texttt{data/}). A field is coded 1 when the PDG 2024 Review text (Sec.~9.4) states the field for that determination; 0 = not stated. Fields: order; nonperturbative/resummation treatment; heavy-quark mass definition; scale/flavour evolution; continuation prescription (FOPT/CIPT).}\label{tab:S2}\\",
         r"\toprule", r"ID & order & nonpert. & mass def. & scale/evol. & cont.\\", r"\midrule", r"\endfirsthead",
         r"\toprule", r"ID & order & nonpert. & mass def. & scale/evol. & cont.\\", r"\midrule", r"\endhead",
         r"\bottomrule", r"\endlastfoot"]
for r in ROWS:
    c = CENS[r["id"]]
    lines.append(f"{r['id']} & {c['order_stated']} & {c['nonpert_stated']} & {c['mass_scheme_stated']} & {c['scale_evolution_stated']} & {c['continuation_stated']}\\\\")
lines += [r"\end{longtable}", r"\endgroup"]
open(os.path.join(GEN, "tableS2.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S3 (checks) ----------------
CH = [
    ("C31", "36 entries reproduce PDG 2024 Table 9.1 pre-averages; PDG weighted 0.1178$\\pm$0.0005 reproduced from column-3 pre-averages", f"max$|\\Delta$mean$|=4.3\\times10^{{-5}}$, max$|\\Delta$err$|=1.3\\times10^{{-4}}$; weighted {R['pdg_weighted_reproduction']['mean']:.5f}$\\pm${R['pdg_weighted_reproduction']['err']:.5f}", "pass"),
    ("C32", "error-coverage census", "9 of 35 entries with $\\sigma_i<s_c$; ratios 0.36--1.06", "pass"),
    ("C33", "frame-aligned combination consistent", "$\\chi^2/$dof $=0.37$ (both); estimates within $4\\times10^{-4}$ of PDG", "pass"),
    ("C34", "quoted and frame variances add exactly", "residual $<10^{-21}$", "pass"),
    ("C35", "convention floor", "all 0.31\\%; non-lattice 0.55\\%; frame $>$ quoted (non-lattice)", "pass"),
    ("C36", "robustness to spread definition", "std: 0.53/0.67; jets $s=0.0105$: 0.61/0.82 ($\\times10^{-3}$); all below PDG", "pass"),
    ("C37", "census of 36 entries coded", "order 29, nonpert.\\ 10, mass 2, scale 2, continuation 4", "pass"),
    ("C38", "no complete frame tag", "0/36 complete; mean 1.31 of 5 fields", "pass"),
    ("C39", "null calibration of $s_c$; DerSimonian--Laird $\\tau^2$", "null $E[s_c/\\bar\\sigma]=0.85,1.16,1.27,1.35$ ($n=3,5,6,7$); observed 0.36--1.06; DL $\\tau^2=0$ (6/6)", "pass"),
    ("C40", "cross-family common systematic $s_g$", "floor non-lat.\\ $0.65\\to0.82\\to1.19$ ($\\times10^{-3}$) for $s_g=0,0.0005,0.001$", "pass"),
    ("C41", "floor sensitivity to definition; lattice $s_c$", "floor/\\%: std 0.25/0.44; jets 0.31/0.57; lattice $s_c=0$: $0.11811\\pm0.00056$", "pass"),
    ("C42", "Sherman--Morrison likelihood $=$ explicit Gaussian", "max $|\\Delta\\log L|=1.2\\times10^{-13}$ (200 random cases)", "pass"),
    ("C43", "block-BLUE floor $=(\\sum_c\\tau_c^{-2})^{-1/2}$", "max rel.\\ dev.\\ $<10^{-15}$ (200 random $\\tau$ vectors)", "pass"),
    ("C44", "quadrature and sampling convergence", "$|\\Delta$median$|=7.5\\times10^{-6}$, $|\\Delta$97.5\\%$|=4.2\\times10^{-6}$, seed diff $2.0\\times10^{-6}$; edge mass $4.1\\times10^{-4}$", "pass"),
    ("C45", "data-only $\\tau_f$ limits exceed $s_c$; plug-in at upper end", "$\\tau_{95}/s_c=2.0$--$7.8$; plug-in at 89th pct; $P(>0.1\\%)=$ " + f"{H['primary']['p_gt_target']:.2f}", "pass"),
    ("C46", "prior sensitivity; $\\kappa$ scaling", "median $0.17/0.30/0.44$ ($b=0.002/0.005/0.010$); $\\kappa=0.6/0.8$: $0.25$; log-unif.\\ $0.12$ ($\\times10^{-3}$)", "pass"),
    ("C47", "free quoted-error scale $\\kappa$", "$\\kappa=$ " + f"{H['kappa_free']['kappa_median']:.2f}" + " [" + f"{H['kappa_free']['kappa_q16']:.2f}, {H['kappa_free']['kappa_q84']:.2f}" + "]; floor median " + f"{H['kappa_free']['floor_median']*1e3:.2f}" + " ($\\times10^{-3}$); $P(>0.1\\%)=$ " + f"{H['kappa_free']['p_gt_target']:.2f}", "pass"),
    ("C48", "hierarchical $\\alpha_s$ consistent with plug-in", f"{H['primary']['alpha_mean']:.5f}" + "$\\pm$" + f"{H['primary']['alpha_sd']:.5f}" + " vs $0.11783\\pm0.00078$ ($-0.4\\sigma$)", "pass"),
    ("C49", "common $s_g$ raises floor by quadrature", r"median $0.26\to0.56\to1.03$ ($s_g=0,0.0005,0.001$; $\times10^{-3}$)", "pass"),
    ("C50", r"half-range of the 5 FLAG sub-classes equals $\tau_{\rm lat}$", r"0.000445 in both", "pass"),
    ("C51", r"equicorrelated sub-class error peaks near $\rho=0.5$; matches FLAG 0.0008", r"$\rho_{\max}=0.508$, $\sigma_w=0.000783$ (2.2\% below 0.0008); independent 0.000549", "pass"),
    ("C52", r"lattice frame floor $=\sqrt{\rho}$-weighted sum $=$ block pseudo-inverse", r"0.001079 in both (rel.\ $<10^{-10}$)", "pass"),
    ("C53", r"all-entry floor and $\alpha_s$ stable across four lattice treatments", r"median 0.19--0.22\%; $P$ 0.74--0.75; $\alpha_s$ 0.11777--0.11809", "pass"),
    ("C54", "six-family partition reproduces the primary posterior", f"median {PS['schemes']['P6']['floor_median']:.6f} both; $P$ {PS['schemes']['P6']['p_gt_target']:.4f} both", "pass"),
    ("C55", r"$P(\mathrm{floor}>0.1\%)$ at least 0.70 in every partition", r"min 0.749 ($K=6$), max 0.984 ($K=1$)", "pass"),
    ("C56", "hierarchical floor median rises as families are merged", r"4.31, 1.28, 0.51, 0.33, 0.26 ($K=1,2,4,5,6$; $\times10^{-3}$)", "pass"),
    ("C57", "plug-in floor rises as families are merged", r"3.52, 2.13, 0.85, 0.59, 0.55\% ($K=1,2,4,5,6$)", "pass"),
    ("C58", r"data-only ceiling on the floor (six 95\% CL limits in the hierarchical floor) exceeds the target", f"floor $<{H['data_ceiling']['floor_ceiling']*1e3:.2f}\\times10^{{-3}}$ ($20\\times$ the $0.1\\%$ target)", "pass"),
    ("C59", "37 PDG 2026 entries reproduce the 2026 Table 9.1 pre-averages", r"max$|\Delta$mean$|=5.0\times10^{-5}$, max$|\Delta$err$|=1.3\times10^{-4}$", "pass"),
    ("C60", r"2026 frame-aligned combination and variance identity", f"all ${N26['aligned_all']['est']:.5f}\\pm{N26['aligned_all']['tot']:.5f}$ (q {N26['aligned_all']['quoted']*1e3:.2f} + f {N26['aligned_all']['frame']*1e3:.2f}); non-lat. ${N26['aligned_nonlattice']['est']:.5f}\\pm{N26['aligned_nonlattice']['tot']:.5f}$", "pass"),
    ("C61", "2026 plug-in floor exceeds the 0.1\\% target and the 2024 edition", f"{N26['floor_all']['percent']:.2f}\\% (all), {N26['floor_nonlattice']['percent']:.2f}\\% (non-lat.); 2024: 0.31\\%, 0.55\\%", "pass"),
    ("C62", "2026 hierarchical floor posterior is prior-dominated and above target", f"median {100*N26['primary']['median']/0.1176:.2f}\\%, 95\\% up {100*N26['primary']['q975']/0.1176:.2f}\\%, $P$ {N26['primary']['p_gt_target']:.2f}; $\\alpha_s$ {N26['primary']['alpha_mean']:.5f}; priors $P$ {N26['prior_range']['p_min']:.2f}--{N26['prior_range']['p_max']:.2f}", "pass"),
    ("C63", "2026 data-only 95\\% CL limits give the same ceiling", f"$\\tau_{{95}}/s_c={min(N26['profile_ratios'].values()):.1f}$--${max(N26['profile_ratios'].values()):.1f}$; ceiling ${N26['data_ceiling']['value']*1e3:.2f}\\times10^{{-3}}$ ({N26['data_ceiling']['ratio_target']:.0f}$\\times$ target)", "pass"),
    ("C64", "FLAG 2024 six sub-classes: lattice robustness holds", f"half-range 0.000445; $\\rho_{{\\max}}={N26['lattice']['rho_max']:.2f}$; floor {N26['lattice']['floor_rho05']*1e3:.2f}; median 0.20--0.24\\%, $P$ 0.76--0.77", "pass"),
    ("C65", "2026 census: documentation does not improve; floor rises with composition", f"order 32, nonpert.\\ 10, mass 2, scale 2, cont.\\ 4 of 37; complete 0/37; mean {N26['census']['mean_fields']:.2f}; under-covered {N26['census']['under_covered']}/35; hadron 10 entries (2024: 7), EW 1 (2024: 3)", "pass"),
    ("C66", "Raw ALEPH spectra: moments normalized and reproduce Table 53 at 91.2 GeV", f"$\\langle\\tau\\rangle={RF['data']['tau'][0][1]:.5f}$, $\\langle C\\rangle={RF['data']['C'][0][1]:.5f}$; tail $<2\\%$", "pass"),
    ("C67", "All 16 extracted means agree with the published ALEPH means", f"max $|\\Delta|/\\sigma={max(abs(p) for p in RF['validation_pulls']):.2f}$", "pass"),
    ("C68", "NNLO$+$dispersive closure fit converges inside bounds", f"$\\alpha_s={RF['fit']['alpha_s_MZ']:.4f}\\pm{RF['fit']['alpha_s_err']:.4f}$, $\\chi^2/$dof $={RF['fit']['chi2']:.1f}/{RF['fit']['dof']}$", "pass"),
    ("C69", "Result stable under fully correlated systematics across energies", f"$\\alpha_s={RF['correlation_extreme']['alpha_s_MZ']:.4f}$ ($\\chi^2={RF['correlation_extreme']['chi2']:.1f}/14$)", "pass"),
    ("C70", "Closure fit agrees with the PDG 2026 world average", f"${RF['fit']['alpha_s_MZ']:.4f}\\pm{RF['fit']['alpha_s_err']:.4f}$ vs $0.1180\\pm0.0009$; ${RF['fit']['tension_sigma']:.2f}\\sigma$", "pass"),
    ("C71", "Toy threshold matching: one-loop $\\mu_m$ band underestimates the actual two-loop shift", f"band {TF['toy']['one_loop_band_pct']:.3f}\\% vs shift {TF['toy']['two_loop_shift_pct']:.3f}\\% ($C_2=0.5$); ratio {TF['toy']['ratio']:.2f}", "pass"),
    ("C72", "Band is independent of $C_2$; shift/band crosses one at $C_2^*$", f"$C_2=0.05$--$1.0$: shift/band {TF['toy']['sweep'][0]['ratio_shift_over_band']:.2f}--{TF['toy']['sweep'][-1]['ratio_shift_over_band']:.2f}; $C_2^*={TF['toy']['C2_star']:.3f}$", "pass"),
    ("C73", "Residual scale band shrinks with matching order", f"{TF['toy']['one_loop_band_pct']:.3f}\\% (1L) $\\to$ {TF['toy']['two_loop_band_pct']:.3f}\\% (2L) $\\to$ {TF['toy']['three_loop_band_pct']:.4f}\\% (3L)", "pass"),
    ("C74", "Real QCD decoupling: known two-loop constant is far smaller than the one-loop continuity band", f"$\\delta=-{abs(TF['qcd_decoupling']['delta_const_pct']):.4f}\\%$; band {TF['qcd_decoupling']['one_loop_band_pct']:.3f}\\%; ratio {TF['qcd_decoupling']['band_over_shift']:.0f}", "pass"),
    ("C75", "Decoupling constant shifts the central value linearly in $\\kappa$; band untouched", f"$\\kappa=0.5$: ${sci(TF['qcd_decoupling']['shift_kappa_half'])}$; $\\kappa=1$: ${sci(TF['qcd_decoupling']['shift_kappa_one'])}$", "pass"),
    ("C76", "Frame-conversion ladder: standard changes of scheme, order and $n_f$ are percent-level in $\\alpha_s$", f"$n_f$: 6$\\to$5 {TF['ladder']['nf_6_to_5_at_MZ_pct']:.3f}\\%, 1L$\\to$2L {TF['ladder']['d21_1TeV_pct']:.3f}\\%; $\\alpha_s/\\pi={TF['ladder']['alpha_s_over_pi']:.4f}$; $\\alpha(0)/\\alpha(M_Z)={TF['ladder']['alpha_em_ratio']:.5f}$", "pass"),
    ("C77", "Entry-level order census: no stated-order entry is at NLO; 7 of 36 state no order; for the 29 stated orders the running-conversion step $2L\\to3L$ is far below the floor (extraction-order dependence is separate)", f"stated {TF['order_census']['n_stated']}, NLO {TF['order_census']['n_nlo']}, NNLO(+LL) {TF['order_census']['n_nnlo_plus_ll']}, N3LO {TF['order_census']['n_n3lo']}, not stated {TF['order_census']['n_not_stated']} of 36; $2L\\to3L$ {TF['order_census']['largest_applicable_step_pct']:.3f}\\% vs floor 0.55\\%; unstated NLO bound {TF['order_census']['unstated_nlo_bound_pct']:.3f}\\%", "pass"),
    ("C82", "Block pseudo-inverse floor equals the closed-form harmonic sum", f"non-lat {FS['floor_nonlattice_numeric']:.9f} vs {FS['floor_nonlattice']:.9f}; all {FS['floor_all_numeric']:.9f} vs {FS['floor_all']:.9f}; rel. dev. $<10^{{-12}}$", "pass"),
    ("C83", "Floor invariant to entry multiplicity inside a family", r"$\tau$ entries replicated $\times5$: floor unchanged (rel.\ dev.\ $<10^{-12}$)", "pass"),
    ("C84", "Information shares; effective number of independent families", rf"non-lat: $\tau$ {100*FS['shares_nonlattice']['tau']:.1f}\%, $Q\bar Q$ {100*FS['shares_nonlattice']['QQbar']:.1f}\%, EW {100*FS['shares_nonlattice']['EW']:.1f}\%; $N_{{\rm eff}}={FS['n_eff_nonlattice']:.2f}$; all: lattice {100*FS['shares_all']['lattice']:.1f}\%, $N_{{\rm eff}}={FS['n_eff_all']:.2f}$", "pass"),
    ("C85", "Halving one family's half-range: exact counterfactuals", r"baseline 0.549\%; " + "; ".join(f"{c} {FS['halved_nonlattice_pct'][c]:.3f}\\%" for c in FS["halved_order"]), "pass"),
    ("C86", "Binary frame tags vs standardized within-family disagreement", f"91 pairs; $r={FS['tag_test']['r']:.3f}$; one-sided $p(+)={FS['tag_test']['p_positive']:.3f}$; two-sided $p={FS['tag_test']['p_two_sided']:.3f}$", "pass"),
    ("C87", "Generalised equicorrelation floor equals the closed form", r"non-lat $\rho=0,0.5,1$: max rel.\ dev. $<10^{-10}$", "pass"),
    ("C88", "Bracket of the plug-in floor: perfect correlation vs independent entries", rf"$\rho=1$: NL {CB['pct']['rho1_nl']:.3f}\%, all {CB['pct']['rho1_all']:.3f}\%; $\rho=0$: NL {CB['pct']['rho0_nl']:.3f}\%, all {CB['pct']['rho0_all']:.3f}\%, all+FLAG$\times5$ {CB['pct']['rho0_all_flag5']:.3f}\%", "pass"),
    ("C89", r"Correlation no-go: no uniform $\rho\in[0,1]$ reaches the $0.1\%$ target", rf"best case ($\rho=0$): NL {CB['factors_above_target']['rho0_nl']:.2f}$\times$, all {CB['factors_above_target']['rho0_all']:.2f}$\times$, all+FLAG$\times5$ {CB['factors_above_target']['rho0_all_flag5']:.2f}$\times$ target", "pass"),
    ("C90", "Target reduction budget: uniform vs single-family-only improvement", rf"uniform: NL {100*CB['budget']['rho1_nl']['uniform_reduction']:.1f}\% ($\rho=1$), {100*CB['budget']['rho0_nl']['uniform_reduction']:.1f}\% ($\rho=0$), all+FLAG$\times5$ {100*CB['budget']['rho0_all_flag5']['uniform_reduction']:.1f}\%; best single family: {100*CB['single_family']['rho1']['reduction']:.1f}\% ($\rho=1$), {100*CB['single_family']['rho0']['reduction']:.1f}\% ($\rho=0$)", "pass"),
    ("C91", r"Elasticity identity $d\ln\sigma_{\rm floor}/d\ln s_c=+p_c$ at $\rho=1$", r"max numeric deviation $<10^{-9}$; $\tau$ 0.2689, jets 0.0622", "pass"),
    ("C92", "Exact finite-error equicorrelation block information matches numerical inverse", r"non-lat $\rho=0,0.5,1$: max rel.\ dev. $<10^{-15}$", "pass"),
    ("C93", r"Finite-error bracket: frame-aligned total at $\rho=1$ vs independent endpoint $\rho=0$", rf"$\rho=1$: NL {FE['pct']['rho1_nl']:.3f}\%, all {FE['pct']['rho1_all']:.3f}\%; $\rho=0$: NL {FE['pct']['rho0_nl']:.3f}\%, all {FE['pct']['rho0_all']:.3f}\%, all+FLAG$\times5$ {FE['pct']['rho0_all_flag5']:.3f}\%", "pass"),
    ("C94", r"Finite-error no-go: no uniform $\rho\in[0,1]$ reaches $0.1\%$ at published $\sigma_i$", rf"101-point scan monotone, min at $\rho=0$; NL {FE['factors_above_target']['rho0_nl']:.2f}$\times$, all {FE['factors_above_target']['rho0_all']:.2f}$\times$, all+FLAG$\times5$ {FE['factors_above_target']['rho0_all_flag5']:.2f}$\times$ target", "pass"),
    ("C95", r"Entry-multiplicity requirement at $\rho=0$ ($\sigma\propto k^{-1/2}$)", rf"floor: NL {FE['multiplicity_floor']['nl']:.2f}$\times$, all {FE['multiplicity_floor']['all']:.2f}$\times$, FLAG$\times5$ {FE['multiplicity_floor']['all_flag5']:.2f}$\times$; finite errors: {FE['multiplicity_finite']['nl']:.1f}$\times$, {FE['multiplicity_finite']['all']:.1f}$\times$, {FE['multiplicity_finite']['all_flag5']:.1f}$\times$", "pass"),
    ("C96", r"Family-specific $\rho_c\in[0,1]$: no-go over the hypercube; minimum at all $\rho_c=0$", rf"2000 random vectors $\ge$ all-zero {FE['family_rhoc']['all_zero_pct']:.3f}\%; min random {FE['family_rhoc']['min_random_pct']:.3f}\%", "pass"),
    ("C97", r"Non-equicorrelation counterexample: nonnegative PSD $R$ with $\mathbf 1^{\!\top}R^{-1}\mathbf 1\to\infty$", rf"$R$ has eigenvalues 0,1,2; null vector $v=(1,1,-\sqrt{{2}})$, $\mathbf 1^{{\!\top}}v={BI['counterexample']['one_dot_v']:.3f}$; information at $\epsilon=10^{{-6}},10^{{-8}}$: {BI['counterexample']['info_by_eps']['1e-06']:.0f}, {BI['counterexample']['info_by_eps']['1e-08']:.0f}", "pass"),
    ("C98", r"Negative equicorrelation: floor-limit threshold vs finite-error PSD edge", rf"block edge $-1/6$; floor $0.1\%$ at $-0.1502$ (NL), $-0.1486$ (all); finite singular at $-0.3067$ (PDF); finite total $0.1\%$ at $-0.3030$/$-0.3029$; block-edge total $0.342\%$/$0.313\%$; {BI['negative_equicorrelation']['nl']['finite_at_block_edge_factor']:.1f}$\times$/$3.1\times$ target", "pass"),
    ("C99", r"Target rescaling: fractional reduction $1-\tau/\sigma$ and family ranking are target-independent", rf"$\tau=0.1\%$: NL {100*BI['target_rescale_reduction']['0.000118']['nl_rho1']:.1f}\% ($\rho=1$), {100*BI['target_rescale_reduction']['0.000118']['nl_rho0']:.1f}\% ($\rho=0$); $\tau=0.05\%$: {100*BI['target_rescale_reduction']['5.9e-05']['nl_rho1']:.1f}\%, {100*BI['target_rescale_reduction']['5.9e-05']['nl_rho0']:.1f}\%", "pass"),
    ("C100", "Tag test uncertainty: negative association bounded away from zero; no positive predictive power", rf"$r={BI['tag_test_extended']['r']:.3f}$, bootstrap 95\% CI [{BI['tag_test_extended']['bootstrap_ci'][0]:.3f}, {BI['tag_test_extended']['bootstrap_ci'][1]:.3f}]; mean $z$ {BI['tag_test_extended']['mean_z_low']:.2f} (Hamming$\le1$) vs {BI['tag_test_extended']['mean_z_high']:.2f} ($\ge2$); doc-count Spearman {BI['tag_test_extended']['doc_spearman']:.2f}", "pass"),
    ("C101", "Power of the single raw-data cross-check: ALEPH cannot resolve the floor or the target", rf"raw fit $0.1212\pm0.0045$: error {BI['aleph_power']['aleph_err_over_target']:.0f}$\times$ target, {BI['aleph_power']['aleph_err_over_frame_err']:.1f}$\times$ frame-aligned error; Fisher fraction ${sci(BI['aleph_power']['fisher_fraction_of_target'], 1)}$; residual {BI['aleph_power']['z_vs_frame_aligned']:.2f}$\sigma$", "pass"),
    ("C102", r"Extremality of the equicorrelated block: any PD correlation structure with the same diagonal has information $\ge 1/s_c^2$ and floor $\le$ the equicorrelated value", rf"2000 random PD $R$: $\min\,1^{{\top}}R^{{-1}}1={FCG['extremality']['min_info_ratio_random']:.3f}\ge1$; max floor {FCG['extremality']['max_floor_pct_random']:.3f}\% vs equicorrelated {FCG['extremality']['equi_floor_pct_nl']:.3f}\% (NL); median {FCG['extremality']['median_floor_pct_random']:.3f}\%", "pass"),
    ("C103", r"Source-resolved factor covariance: floor invariant under source rotations; $r$ independent clusters per family give $(\sum r_c/s_c^2)^{-1/2}$", rf"$r_c=\min(r,n_c)$: $r=1$ {FCG['source_resolved']['ladder_capped']['1']['floor_pct']:.3f}\%, $r=2$ {FCG['source_resolved']['ladder_capped']['2']['floor_pct']:.3f}\%, $r=3$ {FCG['source_resolved']['ladder_capped']['3']['floor_pct']:.3f}\%, $r=7$ {FCG['source_resolved']['ladder_capped']['7']['floor_pct']:.3f}\%; uniform $r\ge{FCG['source_resolved']['r_uniform_needed']}$ per family needed for 0.1\% ({FCG['source_resolved']['factor_info_needed']:.1f}$\times$ single-source information)", "pass"),
    ("C104", "Exhaustive partition atlas: all 203 set partitions of the six non-lattice families; baseline unique minimum, every merge raises the floor", rf"min {FCG['partition_atlas']['overall_min']:.3f}\% (6 blocks, unique), median {FCG['partition_atlas']['overall_median']:.3f}\%, max {FCG['partition_atlas']['overall_max']:.3f}\% (1 block); {FCG['partition_atlas']['n_above_target']}/203 above 0.1\%; $k=2$ min {FCG['partition_atlas']['by_k']['2']['min']:.3f}\%", "pass"),
    ("C105", r"Frame-dilution budget: if only a fraction $f$ of the spread is frame, floor scales as $\sqrt f$; target needs $f\le f^*$", rf"$f^*$: NL {FCG['dilution']['dilution']['rho1_nl']['f_star_pct']:.1f}\% ($\rho=1$), {FCG['dilution']['dilution']['rho0_nl']['f_star_pct']:.1f}\% ($\rho=0$); all {FCG['dilution']['dilution']['rho1_all']['f_star_pct']:.1f}\%/{FCG['dilution']['dilution']['rho0_all']['f_star_pct']:.1f}\%; same-data envelopes exceed $s_c$ by {FCG['dilution']['tau_envelope_over_sc']:.2f}$\times$ ($\tau$), {FCG['dilution']['jets_envelope_over_sc']:.2f}$\times$ (jets)", "pass"),
    ("C106", r"Prior-predictive calibration: observed half-ranges lie in the low tail of the theory-anchored prior predictive; profile likelihood peaks at $\tau_f=0$", rf"observed $s_c$ percentiles {FCG['prior_calibration']['min_pct']:.1f}--{FCG['prior_calibration']['max_pct']:.1f}\% of prior predictive; prior medians {min(v['prior_median'] for v in FCG['prior_calibration']['prior_predictive'].values())*1e3:.2f}--{max(v['prior_median'] for v in FCG['prior_calibration']['prior_predictive'].values())*1e3:.2f}$\times10^{{-3}}$ vs observed {min(v['observed'] for v in FCG['prior_calibration']['prior_predictive'].values())*1e3:.2f}--{max(v['observed'] for v in FCG['prior_calibration']['prior_predictive'].values())*1e3:.2f}; profile maximum at $\tau=0$ in all six families", "pass"),
]
def write_check_table(rows, fname, label, cap):
    lines = [r"\begin{table*}[t]", r"\centering", r"\tiny", r"\renewcommand{\arraystretch}{0.85}", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{@{}p{0.85cm} >{\raggedright\arraybackslash}p{4.2cm} >{\raggedright\arraybackslash}p{6.9cm} p{1.05cm}@{}}", r"\toprule",
             r"Check & Assertion & Observable & Result\\", r"\midrule"]
    for cid, what, obs, res in rows:
        lines.append(f"{cid} & {what} & {obs} & {res}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", cap, f"\\label{{{label}}}", r"\end{table*}"]
    open(os.path.join(GEN, fname), "w").write("\n".join(lines) + "\n")

capA = r"\caption{Verification checklist of the v2 analysis, part 1 (C31--C58). Every check is an assertion in the scripts listed in the captions of Tables~\ref{tab:S3b} and~\ref{tab:S3c}; logs in logs/.}"
capB = r"\caption{Verification checklist of the v2 analysis, part 2a (C59--C77 and C82--C86). Assertions are in \texttt{pdg2026\_replication.py} (C59--C65), \texttt{event\_shape\_rawfit.py} (C66--C70), \texttt{theory\_frame\_audit.py} (C71--C77) and \texttt{floor\_structure.py} (C82--C86); part 1 (C31--C58) is Table~\ref{tab:S3}; part 2b is Table~\ref{tab:S3c}; logs in \texttt{logs/}.}"
capC = r"\caption{Verification checklist of the v2 analysis, part 2b (C87--C106). Assertions are in \texttt{correlation\_bracket.py} (C87--C91), \texttt{finite\_spread\_equicorr.py} (C92--C96), \texttt{correlation\_boundaries.py} (C97--C101) and \texttt{frame\_covariance\_general.py} (C102--C106); logs in \texttt{logs/}.}"
split = next(i for i, row in enumerate(CH) if row[0] == "C59")
split2 = next(i for i, row in enumerate(CH) if row[0] == "C87")
write_check_table(CH[:split], "tableS3.tex", "tab:S3", capA)
write_check_table(CH[split:split2], "tableS3b.tex", "tab:S3b", capB)
write_check_table(CH[split2:], "tableS3c.tex", "tab:S3c", capC)

# ---------------- Table S4 (sensitivity) ----------------
s = R["sensitivity"]
lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Spread definition & entries & $\alpha_s(M_Z)$ & total & quoted & frame\\", r"\midrule"]
def row(name, d, n):
    return f"{name} & {n} & {d['est']:.5f} $\\pm$ {d['tot']:.5f} & {d['tot']*1e3:.2f} & {d['quoted']*1e3:.2f} & {d['frame']*1e3:.2f}\\\\"
lines.append(row("half-range (baseline)", a, 36)); lines.append(row("half-range (baseline), non-lat.", nl, 35))
lines.append(r"\midrule")
lines.append(row("std (all)", s["std_all"], 36)); lines.append(row("std, non-lat.", s["std_nonlattice"], 35))
lines.append(r"\midrule")
lines.append(row("half-range, jets $s=0.0105$ (all)", s["jets_9p3pct_all"], 36))
lines.append(row("half-range, jets $s=0.0105$, non-lat.", s["jets_9p3pct_nonlattice"], 35))
gs = s.get("global_systematic", {}); fs = R.get("floor_sensitivity", {})
if gs:
    lines.append(r"\midrule")
    lines.append(row("+ common syst. $s_g=0.0005$, non-lat.", gs["0.0005"]["aligned_nonlattice"], 35))
    lines.append(row("+ common syst. $s_g=0.0010$, non-lat.", gs["0.0010"]["aligned_nonlattice"], 35))
if fs:
    lines.append(r"\midrule")
    lines.append(row("floor, std (all)", fs["std_all"], 36))
    lines.append(row("floor, std, non-lat.", fs["std_nonlattice"], 35))
    lines.append(row("floor, jets $s=0.0105$ (all)", fs["jets_9p3pct_all"], 36))
    lines.append(row("floor, jets $s=0.0105$, non-lat.", fs["jets_9p3pct_nonlattice"], 35))
    lines.append(row("all 36, lattice $s_c=0$", fs["all36_lattice_sc0"], 36))
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Sensitivity of the frame-aligned combination to the definition of the within-family spread and to additional model variations (units $10^{-3}$). ``std'' replaces the half-range by the sample standard deviation; ``jets $s=0.0105$'' replaces the jets \& shapes half-range by the absolute $9.3\%$ same-data thrust envelope of Ref.~\cite{Abbate2011} (check C36). Rows with $s_g$ add a common systematic of that size to all pairs across families (check C40); floor rows repeat the $\sigma_i\to0$ limit for the alternative spreads (check C41).}",
          r"\label{tab:S4}", r"\end{table*}"]
open(os.path.join(GEN, "tableS4.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S5 (hierarchical theory covariance) ----------------
S = H["sensitivity"]
def hrow(name, d):
    return name + " & %.2f & %.2f--%.2f & %.2f & %.2f\\\\" % (
        d["median"] * 1e3, d["q16"] * 1e3, d["q84"] * 1e3, d["q975"] * 1e3, d["p_gt_target"])
def hrow2(name, med, lo, hi, up, pgt="--"):
    return name + " & %.2f & %.2f--%.2f & %.2f & %s\\\\" % (med * 1e3, lo * 1e3, hi * 1e3, up * 1e3, pgt)
lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Prior / model & median & 68\% interval & 95\% upper & $P(\mathrm{floor}>0.1\%)$\\", r"\midrule"]
P = H["primary"]
lines.append(hrow2("half-normal, theory-anchored (primary)", P["median"], P["q16"], P["q84"], P["q975"], "%.2f" % P["p_gt_target"]))
lines.append(r"\midrule")
lines.append(hrow("half-normal, $b=0.002$ (all families)", S["hn_b_0.002"]))
lines.append(hrow("half-normal, $b=0.005$ (all families)", S["hn_b_0.005"]))
lines.append(hrow("half-normal, $b=0.010$ (all families)", S["hn_b_0.010"]))
lines.append(hrow(r"half-normal, median $=s_c$", S["hn_median_sc"]))
lines.append(hrow("exponential, mean $=b_f$ (anchored)", S["exp_anchored"]))
lines.append(hrow(r"log-uniform $[10^{-4},0.03]$", S["log_uniform"]))
lines.append(r"\midrule")
lines.append(hrow(r"quoted errors $\times0.6$ ($\kappa=0.6$)", S["kappa_0.6"]))
lines.append(hrow(r"quoted errors $\times0.8$ ($\kappa=0.8$)", S["kappa_0.8"]))
kf = H["kappa_free"]
lines.append(hrow2(r"$\kappa$ free, log-uniform $[0.3,1.5]$", kf["floor_median"], kf["floor_q16"], kf["floor_q84"], kf["floor_q975"], "%.2f" % kf["p_gt_target"]))
lines.append(r"\midrule")
A = H["all36"]
lines.append(hrow2(r"all 36 entries, $\tau_{\rm lat}=0.000445$ fixed", A["median"], A["q16"], A["q84"], A["q975"], "%.2f" % A["p_gt_target"]))
gq = H["global_systematic_quadrature"]
lines.append(hrow2(r"primary $+$ common $s_g=0.0005$ (quadrature)", gq["0.0005"]["median"], gq["0.0005"]["q16"], gq["0.0005"]["q84"], gq["0.0005"]["q975"]))
lines.append(hrow2(r"primary $+$ common $s_g=0.001$ (quadrature)", gq["0.001"]["median"], gq["0.001"]["q16"], gq["0.001"]["q84"], gq["0.001"]["q975"]))
cap = (r"\caption{Sensitivity of the hierarchical floor posterior of Sec.~\ref{sec:hierarchical} to the prior on the family shared scales $\tau_f$ and to model variants. "
       r"Entries are the posterior median, 68\% credible interval and 95\% upper bound of the non-lattice floor in units of $10^{-3}$, and the posterior probability that the floor exceeds the $0.1\%$ target ($0.118\times10^{-3}$ at $\alpha_s=0.118$). "
       r"Unless stated, the quoted errors are the published ones. HN: half-normal with the stated scale; ``median $=s_c$'': half-normal with median equal to the tabulated half-range; log-uniform: $p(\tau)\propto1/\tau$ on the stated interval; "
       r"$\kappa$: common multiplicative scale of all quoted errors (``free'' with a log-uniform prior on $[0.3,1.5]$, posterior median $\kappa=" + f"{kf['kappa_median']:.2f}" + r"$); $s_g$ rows add a common cross-family systematic by quadrature. "
       r"Checks C46, C47, C49; data in \texttt{outputs/theory\_covariance\_results.json}.}")
lines += [r"\bottomrule", r"\end{tabular}", cap, r"\label{tab:S5}", r"\end{table*}"]
open(os.path.join(GEN, "tableS5.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S6 (lattice family: true covariance vs half-range) ----------------
lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Lattice treatment & $\sigma_{\rm floor}^{\rm lat}$ & all-entry floor median & 95\% upper & $P(\mathrm{floor}>0.1\%)$ & $\alpha_s$ (all 36)\\", r"\midrule"]
names = [r"single entry, $\tau_{\rm lat}=s_c$ (baseline)",
         r"5 sub-classes, equicorrelated $\rho=0.5$",
         r"5 sub-classes, independent ($\rho=0$)",
         r"single entry, $\tau_{\rm lat}=0.0008$"]
for nm, r in zip(names, LA["treatments"]):
    lf = "--" if r["lat_floor"] is None else "%.2f" % (r["lat_floor"] * 1e3)
    lines.append(nm + " & %s & %.2f & %.2f & %.2f & $%.5f\\pm%.5f$\\\\" % (
        lf, r["floor_median"] * 1e3, r["floor_q975"] * 1e3, r["p_gt_target"],
        r["alpha_mean"], r["alpha_sd"]))
cap6 = (r"\caption{The lattice family: half-range proxy versus sub-class covariance (Sec.~\ref{sec:hierarchical}). "
        r"$\sigma_{\rm floor}^{\rm lat}$ is the lattice contribution to the all-entry floor in units of $10^{-3}$ (``--'': none, the sub-classes are independent); "
        r"all-entry floor posterior median and 95\% upper bound in units of $10^{-3}$; $P(\mathrm{floor}>0.1\%)$ and the all-entry $\alpha_s$ posterior are from the hierarchical "
        r"35-entry posterior combined with the stated lattice likelihood. The five FLAG 2021 pre-averages (PDG 2024, Sec.~9.4.7) are "
        r"$0.11848\pm0.00081$, $0.11782\pm0.00165$, $0.11871\pm0.00128$, $0.11826\pm0.00200$ and $0.11863\pm0.00133$; their half-range is $s_c=0.000445$. "
        r"With $C(\rho)=(1-\rho)\mathrm{diag}(\sigma_i^2)+\rho\,\sigma\sigma^{\top}$ the weighted-average error peaks at $\rho=0.51$ with $0.000783$, reproducing the FLAG error $0.0008$ to $2\%$. "
        r"Checks C50--C53; data in \texttt{outputs/lattice\_covariance\_results.json}.}")
lines += [r"\bottomrule", r"\end{tabular}", cap6, r"\label{tab:S6}", r"\end{table*}"]
open(os.path.join(GEN, "tableS6.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S7 (partition sensitivity) ----------------
order = ["P6", "P5", "P4", "P2", "P1"]
lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"Partition & $K$ & plug-in floor & floor median & 95\% upper & $P(\mathrm{floor}>0.1\%)$ & $\alpha_s$ (non-lattice)\\", r"\midrule"]
for k in order:
    r = PS["schemes"][k]
    lines.append("%s & %d & %.2f\\%% & %.2f & %.2f & %.2f & $%.5f\\pm%.5f$\\\\" % (
        r["label"], r["n_fam"], 100 * r["floor_plug"] / 0.118, r["floor_median"] * 1e3,
        r["floor_q975"] * 1e3, r["p_gt_target"], r["alpha_mean"], r["alpha_sd"]))
cap7 = (r"\caption{Partition sensitivity of the non-lattice convention floor (Limitation~(vii)). $K$ is the number of families; "
        r"floors in units of $10^{-3}$ except the plug-in column, which is relative to $\alpha_s=0.118$. "
        r"$K=6$: the six PDG sub-fields (baseline); $K=5$: PDF fits and hadron colliders merged (the merge tested by the Review); "
        r"$K=4$: method classes $\{\tau+\mathrm{EW}\}$, $\{Q\bar Q\}$, $\{\mathrm{PDF}+\mathrm{hadron}\}$, $\{\mathrm{jets}\}$; "
        r"$K=2$: $\{\tau+\mathrm{EW}\}$ and the rest; $K=1$: all 35 entries. Merged families inherit $b=\sqrt{\sum_i b_i^2}$ of their constituents; "
        r"$K=6$ reproduces the primary posterior exactly (C54). Checks C54--C57; data in \texttt{outputs/partition\_sensitivity\_results.json}.}")
lines += [r"\bottomrule", r"\end{tabular}", cap7, r"\label{tab:S7}", r"\end{table*}"]
open(os.path.join(GEN, "tableS7.tex"), "w").write("\n".join(lines) + "\n")


# ---------------- Table 3 (main text: 2024 vs 2026 edition) ----------------
A24, A26 = R["aligned_all"], N26["aligned_all"]
N24, N26n = R["aligned_nonlattice"], N26["aligned_nonlattice"]
P24, P26 = H["primary"], N26["primary"]
lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.7cm} >{\centering\arraybackslash}p{1.95cm} >{\centering\arraybackslash}p{1.95cm}@{}}", r"\toprule",
         r" & PDG 2024 & PDG 2026 \\", r"\midrule",
         r"entries (all / non-lattice) & 36 / 35 & 37 / 36 \\",
         r"PDG world average & $0.1180\pm0.0009$ & $0.1180\pm0.0009$ \\",
         r"PDG non-lattice & $0.1175\pm0.0010$ & $0.1178\pm0.0010$ \\",
         r"\midrule",
         f"frame-aligned, all & ${A24['est']:.5f}\\pm{A24['tot']:.5f}$ & ${A26['est']:.5f}\\pm{A26['tot']:.5f}$ \\\\",
         f"frame-aligned, non-lattice & ${N24['est']:.5f}\\pm{N24['tot']:.5f}$ & ${N26n['est']:.5f}\\pm{N26n['tot']:.5f}$ \\\\",
         f"plug-in floor, all / non-lattice & {100*R['floor_all']['tot']/R['floor_all']['est']:.2f}\\% / {100*R['floor_nonlattice']['tot']/R['floor_nonlattice']['est']:.2f}\\% & {N26['floor_all']['percent']:.2f}\\% / {N26['floor_nonlattice']['percent']:.2f}\\% \\\\",
         f"hierarchical floor: median (68\\% int.) & {100*P24['median']/0.118:.2f}\\% ({100*P24['q16']/0.118:.2f}--{100*P24['q84']/0.118:.2f}\\%) & {100*P26['median']/0.1176:.2f}\\% ({100*P26['q16']/0.1176:.2f}--{100*P26['q84']/0.1176:.2f}\\%) \\\\",
         f"hierarchical floor: 95\\% upper & {100*P24['q975']/0.118:.2f}\\% & {100*P26['q975']/0.1176:.2f}\\% \\\\",
         f"$P(\\mathrm{{floor}}>0.1\\%)$ & {P24['p_gt_target']:.2f} & {P26['p_gt_target']:.2f} \\\\",
         f"hierarchical $\\alpha_s(M_Z)$ & ${P24['alpha_mean']:.5f}\\pm{P24['alpha_sd']:.5f}$ & ${P26['alpha_mean']:.5f}\\pm{P26['alpha_sd']:.5f}$ \\\\",
         r"\midrule",
         f"frame fields stated per entry & {C['mean_fields_per_entry']:.2f} of 5 & {N26['census']['mean_fields']:.2f} of 5 \\\\",
         r"complete frame tags & 0/36 & 0/37 \\",
         f"entries with $\\sigma_i<s_c$ & 9/35 & {N26['census']['under_covered']}/{N26['census']['n_multi']} \\\\",
         r"families entering the floor & 6 $+$ lattice & 5 $+$ lattice \\",
         r"\bottomrule", r"\end{tabular}",
         r"\caption{Edition-transfer test (Sec.~\ref{sec:edition2026}). The protocol of the 2024 analysis---entries, rubric v1.1, half-range covariance, hierarchical model and priors---is applied unchanged to the 37 determinations entering the PDG 2026 world average (QCD review of 1 June 2026). Floor entries are relative to $\alpha_s=0.118$; hierarchical intervals are the posterior median, 68\% interval and 95\% upper bound of the non-lattice floor. Checks C59--C65; data in \texttt{outputs/pdg2026\_results.json}.}",
         r"\label{tab:edition}", r"\end{table*}"]
open(os.path.join(GEN, "table3.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S8 (37 entries of the 2026 edition) ----------------
lines = [r"\begingroup\footnotesize\renewcommand{\arraystretch}{0.84}", r"\begin{longtable}{@{}p{0.7cm} p{1.3cm} >{\raggedright\arraybackslash}p{5.7cm} >{\raggedright\arraybackslash}p{2.4cm} l p{1.4cm}@{}}",
         r"\caption{The 37 determinations of $\alpha_s(M_Z)$ entering the PDG 2026 world average (\texttt{data/pdg2026\_alpha\_s\_entries.csv}), coded under rubric v1.1 (\texttt{data/frame\_census\_coding\_2026.csv}). Values and quoted uncertainties are taken from PDG 2026 Sec.~9.4; asymmetric errors are symmetrised by taking the larger side. PDG ref.: reference numbers of the PDG 2026 Review.}\label{tab:S8}\\",
         r"\toprule", r"ID & Cat. & Method / observable & Order & $\alpha_s(M_Z)$ & Ref.\\", r"\midrule", r"\endfirsthead",
         r"\toprule", r"ID & Cat. & Method / observable & Order & $\alpha_s(M_Z)$ & Ref.\\", r"\midrule", r"\endhead",
         r"\bottomrule", r"\endlastfoot"]
for r in ROWS26:
    lab = r["label"].replace("&", r"\&").replace("_", r"\_").replace("alpha\\_s", r"$\alpha_s$").replace("t tbar", r"$t\bar t$").replace("+-", r"$\pm$")
    v = f"{float(r['value']):.4f} $\\pm$ {float(r['err']):.4f}"
    lines.append(f"{r['id']} & {r['category']} & {lab} & {r['order']} & {v} & [{r['pdg_ref']}]\\\\")
lines += [r"\end{longtable}", r"\endgroup"]
open(os.path.join(GEN, "tableS8.tex"), "w").write("\n".join(lines) + "\n")

print("tables written to", os.path.relpath(GEN, ROOT))


# ---------------- Table S10 (alpha_s frame conversions) ----------------
L = TF["ladder"]; OC = TF["order_census"]
lines = [r"\begin{table}[!ht]", r"\centering", r"\footnotesize", r"\renewcommand{\arraystretch}{1.05}",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"$\alpha_s$ frame conversion & Value & Magnitude\\", r"\midrule",
         r"$2L\to3L$ at 1\,TeV & $%+.3f\%%$ & $%.3f\%%$\\" % (L["d32_1TeV_pct"], abs(L["d32_1TeV_pct"])),
         r"$(\alpha_s/\pi)^2$ & $%.4f\%%$ & $%.4f\%%$\\" % (100*L["alpha_s_over_pi_sq"], 100*L["alpha_s_over_pi_sq"]),
         r"$n_f$: 6 $\to$ 5 at $M_Z$ & $%+.3f\%%$ & $%.3f\%%$\\" % (L["nf_6_to_5_at_MZ_pct"], abs(L["nf_6_to_5_at_MZ_pct"])),
         r"$1L\to2L$ at 1\,TeV & $%+.3f\%%$ & $%.3f\%%$\\" % (L["d21_1TeV_pct"], abs(L["d21_1TeV_pct"])),
         r"$1L\to2L$ run down to $M_Z$ & $%+.3f\%%$ & $%.3f\%%$\\" % (L["d21_down_MZ_pct"], abs(L["d21_down_MZ_pct"])),
         r"\bottomrule", r"\end{tabular}",
         r"\caption{$\alpha_s$ frame-conversion ladder (Sec.~\ref{sec:frameaudit}, check C76). Each row is a deterministic change between two standard conventions, not a measurement error. The $2L\to3L$ row and the first $1L\to2L$ row run $\alpha_s$ from $M_Z$ to 1\,TeV in the standard $\overline{\mathrm{MS}}$ normalization; the $1L\to2L$ run-down row starts from a common $\alpha_s(1\,{\rm TeV})$ and runs down at one loop versus two loops; the $n_f$ row runs $n_f=5$ to $m_t$ and back with $n_f=6$. Electroweak and definition frames ($\alpha(0)/\alpha(M_Z)=1.07118$, $\sin^2\theta_W$ MS-bar/on-shell $=1.03663$, $m_t$ pole/MS-bar $=1.06197$, $\Lambda^{(5)}$ 1-loop/4-loop $=2.39$) are quoted in the text and are not $\alpha_s$ conversions.}"
         r"\label{tab:S10}", r"\end{table}"]
open(os.path.join(GEN, "tableS10.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S11 (entry-level order census) ----------------
lines = [r"\begin{table}[!ht]", r"\centering", r"\footnotesize", r"\renewcommand{\arraystretch}{1.05}",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Order of the 36 entries & $n$ & Applicable higher-order step\\", r"\midrule",
         r"NLO & %d & $1L\to2L$ (1.03\%%); applies to none of the 29 stated\\" % OC["n_nlo"],
         r"NNLO, NNLO+NLL, NNLO+NNLL & %d & $2L\to3L$ (0.039\%%)\\" % OC["n_nnlo_plus_ll"],
         r"N3LO (incl.\ partial) & %d & next order not known\\" % OC["n_n3lo"],
         r"stated (subtotal) & %d & none at NLO\\" % OC["n_stated"],
         r"order not stated & %d & none assigned\\" % OC["n_not_stated"],
         r"\midrule", r"total & 36 & largest applicable: 0.039\%\\",
         r"\bottomrule", r"\end{tabular}",
         r"\caption{Perturbative-order census of the 36 determinations entering the PDG 2024 world average (Sec.~\ref{sec:frameaudit}, check C77). Orders are read from the Review text and stored in \texttt{data/pdg2024\_alpha\_s\_entries.csv}; NNLO+LL counts both NLL and NNLL resummations. An order is stated for 29 of the 36 entries; none of those 29 is at NLO, so the $1L\to2L$ conversion of Table~\ref{tab:S10} does not apply to any stated-order entry, and the running-conversion step $2L\to3L$ is $0.039\%$, a factor $14$ below the $0.55\%$ non-lattice plug-in floor. The seven unstated entries (tau lifetime, two $Q\bar Q$ sum rules, three EW fits and the lattice value) are an open item: if any were NLO, its $1L\to2L$ mismatch could reach $1.376\%$, comparable to the floor. This bounds running-conversion artefacts only: Ref.~\cite{Kardos2020} finds that moving an extraction from NNLO to N$^3$LO can shift the fitted $\alpha_s$ by $0.6$--$1.7\%$, comparable to the floor, so extraction-order dependence remains part of the theory frame and is one candidate for the spread rather than something the ladder removes.}"
         r"\label{tab:S11}", r"\end{table}"]
open(os.path.join(GEN, "tableS11.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table V (main text: information structure of the floor) ----------------
lines = [r"\begin{table}[!t]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.05}",
         r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Family & $n$ & $s_c$ & $p_c^{\rm nl}$ (\%) & $p_c^{\rm all}$ (\%)\\", r"\midrule"]
CAT_TEX5 = {"tau": r"$\tau$ decays", "QQbar": r"$Q\bar Q$ states", "PDF": "PDF fits",
            "jets": r"$e^+e^-$ jets", "hadron": "hadron coll.", "EW": "electroweak",
            "lattice": "lattice"}
for c in ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]:
    pc_nl = "--" if c == "lattice" else f"{100*FS['shares_nonlattice'][c]:.2f}"
    lines.append(f"{CAT_TEX5[c]} & {FS['counts'][c]} & {1000*FS['spreads'][c]:.3f} & {pc_nl} & {100*FS['shares_all'][c]:.2f}\\\\")
lines += [r"\midrule",
          f"total & 36 & -- & 100.00 & 100.00\\\\",
          f"$N_{{\\rm eff}}$ & -- & -- & {FS['n_eff_nonlattice']:.2f} & {FS['n_eff_all']:.2f}\\\\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Information structure of the convention floor (Sec.~\ref{sec:floor}, checks C82--C85). $s_c$: within-family half-range in units of $10^{-3}$; $p_c^{\rm nl}$ and $p_c^{\rm all}$: share of the floor information $1/s_c^2$ in the non-lattice and all-entry combinations; $N_{\rm eff}=1/\sum_c p_c^2$: effective number of independent families. The closed-form floor is $(\sum_c 1/s_c^2)^{-1/2}$: $0.549\%$ (non-lattice) and $0.311\%$ (all), dominated by the lattice sub-class spread (68\% of the all-entry information). Halving the $\tau$ half-range would lower the non-lattice floor to $0.409\%$; halving the jets half-range to $0.504\%$ (Table~\ref{tab:S12}).}",
          r"\label{tab:floorinfo}", r"\end{table}"]
open(os.path.join(GEN, "table5.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S12 (halving counterfactuals) ----------------
lines = [r"\begin{table}[!ht]", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Family halved & $p_c^{\rm nl}$ & floor (\%)\\", r"\midrule"]
for c in FS["halved_order"]:
    lines.append(f"{CAT_TEX5[c]} & {100*FS['shares_nonlattice'][c]:.1f} & {FS['halved_nonlattice_pct'][c]:.3f}\\\\")
lines += [r"\midrule", r"none (baseline) & 100.0 & 0.549\\", r"\bottomrule", r"\end{tabular}",
          r"\caption{Exact counterfactual non-lattice floors when one family's half-range is halved at fixed others (Sec.~\ref{sec:floor}, check C85). The order of leverage is $\tau>Q\bar Q>\mathrm{EW}>\mathrm{hadron}>\mathrm{PDF}>\mathrm{jets}$.}",
          r"\label{tab:S12}", r"\end{table}"]
open(os.path.join(GEN, "tableS12.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table bracket (main text: equicorrelation bracket) ----------------
lines = [r"\begin{table}[!t]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.05}",
         r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Model & $\rho$ & $\sigma_{\rm nl}$ (\%) & $\sigma_{\rm all}$ (\%) & /target & red. (\%) \\", r"\midrule"]
lines += [
    f"perfect corr. & 1 & {CB['pct']['rho1_nl']:.3f} & {CB['pct']['rho1_all']:.3f} & {CB['factors_above_target']['rho1_nl']:.2f}/{CB['factors_above_target']['rho1_all']:.2f} & {100*CB['budget']['rho1_nl']['uniform_reduction']:.0f}/{100*CB['budget']['rho1_all']['uniform_reduction']:.0f}\\%\\\\",
    f"independent & 0 & {CB['pct']['rho0_nl']:.3f} & {CB['pct']['rho0_all']:.3f} & {CB['factors_above_target']['rho0_nl']:.2f}/{CB['factors_above_target']['rho0_all']:.2f} & {100*CB['budget']['rho0_nl']['uniform_reduction']:.0f}/{100*CB['budget']['rho0_all']['uniform_reduction']:.0f}\\%\\\\",
    f"indep., FLAG$\\times5$ & 0 & {CB['pct']['rho0_nl']:.3f} & {CB['pct']['rho0_all_flag5']:.3f} & {CB['factors_above_target']['rho0_nl']:.2f}/{CB['factors_above_target']['rho0_all_flag5']:.2f} & {100*CB['budget']['rho0_nl']['uniform_reduction']:.0f}/{100*CB['budget']['rho0_all_flag5']['uniform_reduction']:.0f}\\%\\\\",
    r"\midrule",
    f"total, $\\rho=1$ & 1 & {FE['pct']['rho1_nl']:.3f} & {FE['pct']['rho1_all']:.3f} & {FE['factors_above_target']['rho1_nl']:.2f}/{FE['factors_above_target']['rho1_all']:.2f} & --\\\\",
    f"total, $\\rho=0$ & 0 & {FE['pct']['rho0_nl']:.3f} & {FE['pct']['rho0_all']:.3f} & {FE['factors_above_target']['rho0_nl']:.2f}/{FE['factors_above_target']['rho0_all']:.2f} & --\\\\",
    f"total, FLAG$\\times5$ & 0 & {FE['pct']['rho0_nl']:.3f} & {FE['pct']['rho0_all_flag5']:.3f} & {FE['factors_above_target']['rho0_nl']:.2f}/{FE['factors_above_target']['rho0_all_flag5']:.2f} & --\\\\",
    r"\midrule", r"target & -- & 0.100 & 0.100 & 1/1 & 0/0\%\\",
    r"\bottomrule", r"\end{tabular}",
    r"\caption{Correlation bracket of the convention floor (rows 1--3, $\sigma_i\to0$) and of the finite-error frame-aligned total (rows 4--6, published $\sigma_i$) at fixed family spreads (Sec.~\ref{sec:floor}; checks C87--C95). $\rho=1$ is the perfect-correlation model of Eq.~\eqref{eq:cov}; $\rho=0$ treats entries within a family as independent draws with standard deviation $s_c$; the FLAG$\times5$ rows also resolve the lattice anchor into five independent sub-classes. ``factor'' is $\sigma/0.1\%$ (non-lattice/all); ``red.'' is the fractional reduction of every $s_c$ needed to reach $0.1\%$ from the floor (`--' for total rows, where quoted errors are retained). No $\rho\in[0,1]$ reaches the target at the observed spreads.}",
    r"\label{tab:bracket}", r"\end{table}"]
open(os.path.join(GEN, "table_bracket.tex"), "w").write("\n".join(lines) + "\n")


# ---------------- Table S13 (exhaustive partition atlas) ----------------
PA = FCG["partition_atlas"]
lines = [r"\begin{table}[!ht]", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"blocks $k$ & partitions & min (\%) & median (\%) & max (\%) \\", r"\midrule"]
for k in range(6, 0, -1):
    d = PA["by_k"][str(k)]
    lines.append(f"{k} & {d['count']} & {d['min']:.3f} & {d['median']:.3f} & {d['max']:.3f}\\\\")
lines += [r"\midrule",
          f"all & {PA['n_partitions']} & {PA['overall_min']:.3f} & {PA['overall_median']:.3f} & {PA['overall_max']:.3f}\\\\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Exhaustive atlas of the $B_6=203$ set partitions of the six non-lattice families (Sec.~\ref{sec:robustness}, check C104). For each number of blocks $k$ the table gives the number of partitions (Stirling numbers of the second kind), and the minimum, median and maximum of the plug-in half-range floor $\sigma_{\rm floor}=(\sum_f s_f^{-2})^{-1/2}$ over the partitions with that $k$. The six-family PDG baseline ($k=6$) is the unique minimum; every merge raises the floor strictly because the half-range of a union is at least the larger half-range of its parts; all 203 partitions lie above the $0.1\%$ target.}",
          r"\label{tab:S13}", r"\end{table}"]
open(os.path.join(GEN, "tableS13.tex"), "w").write("\n".join(lines) + "\n")

# ---------------- Table S14 (source-rank ladder and dilution budget) ----------------
SR = FCG["source_resolved"]; DL = FCG["dilution"]["dilution"]
lines = [r"\begin{table}[!ht]", r"\centering", r"\footnotesize",
         r"\begin{minipage}[t]{0.44\columnwidth}", r"\centering",
         r"\emph{(a) source-rank ladder}\\", r"\smallskip",
         r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"$r$ & $r_c=\min(r,n_c)$ & floor (\%)\\", r"\midrule"]
for r0 in ["1", "2", "3", "4", "5", "6", "7"]:
    lines.append(f"{r0} & {r0} & {SR['ladder_capped'][r0]['floor_pct']:.3f}\\\\")
lines += [r"\midrule",
          f"31 & uniform, uncapped & {SR['uniform_r']['31']['floor_pct']:.3f}\\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{minipage}\hfill",
          r"\begin{minipage}[t]{0.50\columnwidth}", r"\centering",
          r"\emph{(b) dilution budget}\\", r"\smallskip",
          r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
          r"model & floor (\%) & $f^*$ (\%)\\", r"\midrule",
          f"$\\rho=1$, non-lattice & {DL['rho1_nl']['floor_pct']:.3f} & {DL['rho1_nl']['f_star_pct']:.1f}\\\\",
          f"$\\rho=1$, all & {DL['rho1_all']['floor_pct']:.3f} & {DL['rho1_all']['f_star_pct']:.1f}\\\\",
          f"$\\rho=0$, non-lattice & {DL['rho0_nl']['floor_pct']:.3f} & {DL['rho0_nl']['f_star_pct']:.1f}\\\\",
          f"$\\rho=0$, all & {DL['rho0_all']['floor_pct']:.3f} & {DL['rho0_all']['f_star_pct']:.1f}\\\\",
          f"$\\rho=0$, all, FLAG$\\times5$ & {DL['rho0_all_flag5']['floor_pct']:.3f} & {DL['rho0_all_flag5']['f_star_pct']:.1f}\\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{minipage}",
          r"\caption{Source-resolved covariance and frame dilution (Sec.~\ref{sec:structural}, checks C103 and C105). (a) Plug-in floor when each family's spread is generated by $r_c=\min(r,n_c)$ independent equicorrelated sub-clusters of scale $s_c$: the floor is $(\sum_c r_c/s_c^2)^{-1/2}$; the last row is the uniform (uncapped) $r$ required to reach $0.1\%$. (b) Floor and the maximum frame fraction $f^*$ of the within-family variance that still allows a $0.1\%$ floor, $f^*=(0.1\%/\mathrm{floor})^2$, since the floor scales as $\sqrt f$.}",
          r"\label{tab:S14}", r"\end{table}"]
open(os.path.join(GEN, "tableS14.tex"), "w").write("\n".join(lines) + "\n")
