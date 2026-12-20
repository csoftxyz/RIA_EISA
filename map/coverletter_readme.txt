20 December 2026

Editor-in-Chief
Newton, Cell Press

Re: Manuscript "When 1% Is Just a Different Map: Separating Physics from
Convention in Precision Particle Physics"
Yuxuan Zhang, Weitong Hu, Wei Zhang

Dear Editor,

We are submitting the manuscript above for consideration in Newton. We believe
it speaks directly to the journal's "bigger picture" remit: as the precision
frontier moves toward per-mille determinations of the strong coupling, the most
consequential disagreement in the literature may no longer be between theories
but between conventions used to analyse the same data.

The problem is concrete. Published determinations of alpha_s(M_Z) from the same
LEP thrust data span 0.1135 to 0.1240, a 9% envelope driven by resummation order
and hadronization treatment. On the same ALEPH tau spectral data, CIPT and FOPT
differ by 6% at m_tau, and the PDG assigns half of that difference as a theory
error. The CDF II W-mass measurement sits about 78 MeV above the predicted
value, while later measurements are closer to the prediction. A CERN task force
on event-shape alpha_s and the Snowmass per-mille programme show that this is a
community-scale methodological problem, not a dispute between two groups.

Our contribution is an operational audit rather than a new measurement. We
 organise the choices that enter a precision prediction into nine layers and
four conceptual classes, state an invariant-first discipline -- convert or
match first, compare second -- and define a small alignment ledger: the apparent
gap Delta_app, the documented width E_doc, the standard difference pull z, and
a bounded mismatch index M = max(0, 1 - 1/z) that is always reported beside the
gap and the pull. We apply the ledger to the three disputes above using only
published central values and quoted uncertainties; no refit is performed. The
leading results are a 9.3% same-data thrust spread, a 6.3% tau-organization
spread, a thrust-versus-lattice pull of 3.6 with M = 0.72 whose open residual
(3.1%) sits below one perturbative order, and a CDF II pull of 7.19 (6.66 with
the published Gfitter theory width) with M = 0.86 (0.85). The wrong-frame
top-mass insertion often mentioned in this context is explicitly labelled a
teaching counterfactual with the wrong sign, not an explanation of the excess.

We want to be precise about what is and is not new. The paper reports no new
physics result and no new multi-loop calculation. The Standard Model two-loop
table is a fixed-flavour shape test; a toy threshold model is used to make the
methodological point transparent, and the structure is then repeated in real
QCD with the known two-loop decoupling constant. What we offer is a reusable,
tested instrument for deciding which part of an apparent discrepancy is physics
and which part is a coordinate choice, at a time when the field's target is
ten times smaller than the effects catalogued here. We would be glad if the
editors considered a Perspective treatment more appropriate; the content can
be reshaped accordingly.

Reproducibility is built into the submission. The ancillary package contains
the manuscript source, a claim-to-code ledger (VERIFICATION.md, 34 checks),
eleven verification programs, four figure programs, a shared constants module,
all logs and machine-readable outputs, and fourteen figures in both PNG and
vector PDF. A single command, "cd code && bash run_all.sh", rebuilds every
number and figure in under a minute; every verifier ends in assertions and the
cascade stops on the first failure. We also include an illustrated readme
(readme.html and readme.pdf) with one 3D portrait for each of the seventeen
programs, generated from the package's own JSON outputs, so that an editor or
referee can see the structure of the computation before opening a single script.

The authors declare no competing interests. Generative AI tools were used only
to give critical feedback on earlier drafts and to assist with language
editing; the authors reviewed and edited all content and take full
responsibility for the publication. This manuscript is original, has not been
published previously, and is not under consideration elsewhere. All authors
have approved the submitted version.

We thank you for considering the manuscript and look forward to your decision.

Sincerely,

Yuxuan Zhang, on behalf of all authors
Jilin University, Changchun 130012, China
Lead contact; correspondence: csoft@live.cn
ORCID: 0009-0007-9994-0172

Enclosures: paper_newton.tex / paper_newton.pdf; VERIFICATION.md; A-analytic-
continuation.md; code/ (17 programs including run_all.sh); logs/; outputs/;
figures/; readme.html; readme.pdf; coverletter_readme.txt; Declaration of
Interest Statement.txt; graphical abstract and its caption.
