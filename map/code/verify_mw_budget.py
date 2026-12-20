#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_mw_budget.py (C29) — minimal real-dispute worked example.

Decomposition of the CDF II W-mass residual with a PUBLISHED electroweak
parametrization (Awramik, Czakon, Freitas & Weiglein, PRD 69, 053006
(2004), eqs. (6)-(9); theory truncation estimate ~4 MeV from their
eq. (10)).  This is an input/scheme/truncation SENSITIVITY BUDGET, not a
new electroweak global fit; correlations and the full radiative
corrections are treated only at the level of that parametrization.

Three structurally different terms are kept apart, mirroring the audit:

  input       propagation of present direct uncertainties (m_t, M_H, M_Z,
              Delta_alpha_had, alpha_s);
  truncation  missing higher-order electroweak terms (Awramik estimate);
  coordinate  a wrong-frame SETUP ERROR: inserting the MS-bar mass
              m_t(m_t) into the on-shell pole-mass formula without the
              pole/MS conversion.  It is removable, has a definite sign,
              and is NOT a theory uncertainty.  Since the third revision
              this counterfactual and the one-loop-only conversion
              residual are reported as supplemental Remark S1 (a
              pedagogical illustration), NOT as rows of the main budget.

The main (formal) decomposition reports the documented components
(input quadrature + published electroweak truncation + the CDF II
experimental uncertainty), the standard difference pull
z = Delta_app / E_doc, and the bounded mismatch index
M = max(0, 1 - 1/z) of the alignment ledger (C30, ledger E).

The mixing angle is a derived quantity in this on-shell/G_mu scheme: its
OS/MS difference (checked elsewhere, ~3.7%) must not be propagated as an
independent W-mass error (that would double count).
"""
import numpy as np

from sm_common import MT_POLE, MT_MS, ALPHA_S_MZ, MZ, get_logger, dump

log = get_logger("verify_mw_budget")

# --- Awramik et al. 2004, eq. (9) coefficients (M_H >= 100 GeV) -----------
MW0 = 80.3779  # GeV
C = dict(c1=0.05263, c2=0.010239, c3=0.000954, c4=-0.000054,
         c5=1.077, c6=0.5252, c7=0.0700, c8=0.004102, c9=0.000111,
         c10=0.0774, c11=115.0)

# --- modern direct inputs (PDG-level representative values) ---------------
MH = 125.25                 # GeV
MZ_IN = 91.1876             # GeV
DALPHA_LEPT = 0.0314977    # Awramik eq. (5)
DALPHA_HAD = 0.0276        # representative data-driven Delta_alpha_had^(5)(MZ)
DALPHA = DALPHA_LEPT + DALPHA_HAD
AS = ALPHA_S_MZ            # 0.1180

SIG = dict(mt=0.29, mh=0.17, mz=0.0021, dalpha_had=1.0e-4, alpha_s=0.0009)

CDF_MW = 80.4335           # GeV, Aaltonen et al. (CDF II), Science 376, 170 (2022)
CDF_SIG = 0.0094           # GeV total


def mw_awramik(mt=MT_POLE, mh=MH, mz=MZ_IN, dalpha=DALPHA, alpha_s=AS):
    """W mass in GeV from the Awramik et al. compact parametrization."""
    dH = np.log(mh / 100.0)
    dh = (mh / 100.0) ** 2
    dt = (mt / 174.3) ** 2 - 1.0
    dZ = mz / 91.1875 - 1.0
    da = dalpha / 0.05907 - 1.0
    das = alpha_s / 0.119 - 1.0
    return (MW0
            - C["c1"] * dH - C["c2"] * dH ** 2 + C["c3"] * dH ** 4
            + C["c4"] * (dh - 1.0)
            - C["c5"] * da + C["c6"] * dt - C["c7"] * dt ** 2
            - C["c8"] * dH * dt + C["c9"] * dh * dt
            - C["c10"] * das + C["c11"] * dZ)


mw_sm = mw_awramik()
gap_mev = (CDF_MW - mw_sm) * 1e3
log.info("SM W mass (Awramik parametrization, modern inputs) = %.4f GeV", mw_sm)
log.info("CDF II residual = %.1f MeV (CDF total uncertainty %.1f MeV)",
         gap_mev, CDF_SIG * 1e3)

# --- 1) parametric input propagation (central finite differences) --------
def deriv(name, delta):
    kw = {name: None}
    if name == "dalpha_had":
        up = mw_awramik(dalpha=DALPHA + delta)
        dn = mw_awramik(dalpha=DALPHA - delta)
    else:
        up = mw_awramik(**{name: globals()[ {"mt": "MT_POLE", "mh": "MH",
                                             "mz": "MZ_IN",
                                             "alpha_s": "AS"}[name] ] + delta})
        dn = mw_awramik(**{name: globals()[ {"mt": "MT_POLE", "mh": "MH",
                                             "mz": "MZ_IN",
                                             "alpha_s": "AS"}[name] ] - delta})
    return (up - dn) / (2 * delta)


d_mt = deriv("mt", 0.05)          # GeV/GeV
d_mh = deriv("mh", 0.05)
d_mz = deriv("mz", 1e-4)          # GeV/GeV
d_da = deriv("dalpha_had", 1e-5)  # GeV per unit Delta_alpha
d_as = deriv("alpha_s", 1e-4)     # GeV per unit alpha_s

terms_mev = {
    "mt": abs(d_mt) * SIG["mt"] * 1e3,
    "mh": abs(d_mh) * SIG["mh"] * 1e3,
    "mz": abs(d_mz) * SIG["mz"] * 1e3,
    "dalpha_had": abs(d_da) * SIG["dalpha_had"] * 1e3,
    "alpha_s": abs(d_as) * SIG["alpha_s"] * 1e3,
}
input_budget = float(np.sqrt(sum(v ** 2 for v in terms_mev.values())))
for k, v in terms_mev.items():
    log.info("input term %-11s: %.2f MeV (1 sigma)", k, v)
log.info("C29 input parametric budget (quadrature) = %.2f MeV", input_budget)

# --- 2) truncation: published higher-order estimate ----------------------
ew_trunc_mev = 4.0  # Awramik et al. eq. (10), M_H < 300 GeV
log.info("electroweak higher-order truncation estimate ~%.0f MeV (literature)",
         ew_trunc_mev)

# --- 3) supplemental Remark S1: coordinate / frame-mismatch setup error ---
mw_wrong_frame = mw_awramik(mt=MT_MS)
frame_shift_mev = (mw_wrong_frame - mw_sm) * 1e3
log.info("Remark S1 (pedagogical counterfactual, supplemental): inserting "
         "m_t(m_t)=%.1f GeV into the pole formula shifts M_W by %.1f MeV "
         "(wrong-frame setup error, not an uncertainty)",
         MT_MS, frame_shift_mev)

# one-loop pole/MS conversion and its order residual (illustration)
t_mt = np.log(MT_POLE / MZ)
a_mt = ALPHA_S_MZ / (1 + (23 / 3) / (2 * np.pi) * ALPHA_S_MZ * t_mt)
conv_1l = 1 + 4 * a_mt / (3 * np.pi)
mt_from_ms_1l = MT_MS * conv_1l
conv_resid_gev = MT_POLE - mt_from_ms_1l
conv_resid_mev = abs(d_mt) * conv_resid_gev * 1e3
log.info("Remark S1 (supplemental): 1-loop pole/MS factor %.5f; converting "
         "%.1f GeV gives %.2f GeV, residual %.2f GeV (~%.0f MeV in M_W): "
         "omitted higher-order conversion terms, removed by the known "
         "multi-loop conversion",
         conv_1l, MT_MS, mt_from_ms_1l, conv_resid_gev, conv_resid_mev)

# --- 4) formal decomposition: documented components, pull, mismatch index -
explained_sm_mev = float(np.hypot(input_budget, ew_trunc_mev))
unexplained_mev = gap_mev - explained_sm_mev
e_doc_mev = float(np.sqrt(input_budget ** 2 + ew_trunc_mev ** 2
                          + (CDF_SIG * 1e3) ** 2))
z_mw = gap_mev / e_doc_mev
m_mw = max(0.0, 1.0 - 1.0 / z_mw)
# Alternative documented theory width: published Gfitter global indirect
# fit total M_W uncertainty 7.0 MeV (Haller et al., EPJC 78, 675 (2018)),
# which includes correlations, indirect constraints, and the mt/theory
# components. It is an ALTERNATIVE E_doc, not additive to the direct budget.
gfitter_theory_mev = 7.0
e_doc_gf = float(np.hypot(gfitter_theory_mev, CDF_SIG * 1e3))
z_gf = gap_mev / e_doc_gf
m_gf = max(0.0, 1.0 - 1.0 / z_gf)
# independent cross-check: our direct central value vs Gfitter prediction
gfitter_mw = 80.354
central_diff_mev = (mw_sm - gfitter_mw) * 1e3
log.info("formal: documented SM-side quadrature = %.2f MeV; unexplained "
         ">= %.1f MeV of the %.1f MeV residual", explained_sm_mev,
         unexplained_mev, gap_mev)
log.info("formal: E_doc=%.2f MeV; pull z=%.2f; M=%.3f (ledger E)",
         e_doc_mev, z_mw, m_mw)
log.info("robustness: Gfitter total theory sigma 7.0 MeV -> E_doc=%.2f, "
         "z=%.2f, M=%.3f; direct central %.1f MeV from 80.354 GeV",
         e_doc_gf, z_gf, m_gf, central_diff_mev)

# --- assertions -----------------------------------------------------------
assert 80.33 < mw_sm < 80.38, "SM central value outside expected corridor"
assert 60 < gap_mev < 90, f"unexpected CDF gap {gap_mev:.1f} MeV"
assert 1.0 < input_budget < 7.0, f"input budget {input_budget:.2f} MeV"
assert -75 < frame_shift_mev < -45, f"frame shift {frame_shift_mev:.1f} MeV"
assert 5 < conv_resid_mev < 25, f"1L conversion residual {conv_resid_mev:.1f} MeV"
# documented legitimate SM-side terms remain far below the CDF residual
assert input_budget + ew_trunc_mev < 0.25 * gap_mev
# the large coordinate artifact has the WRONG SIGN to explain a positive excess
assert frame_shift_mev < 0
# formal decomposition: pull and bounded index
assert 5.0 < explained_sm_mev < 6.0
assert 70.0 < unexplained_mev < 75.0
assert 7.0 < z_mw < 7.4, f"CDF pull {z_mw:.2f}"
assert 0.85 < m_mw < 0.87, f"CDF mismatch index {m_mw:.3f}"
assert 6.4 < z_gf < 6.9, f"Gfitter-width pull {z_gf:.2f}"
assert 0.83 < m_gf < 0.87
assert abs(central_diff_mev) < 2.0

log.info("C29 PASS: CDF II residual %.0f MeV; documented SM-side terms "
         "%.1f MeV (quadrature) leave >= %.0f MeV unexplained; pull "
         "z=%.1f-%.1f (direct/Gfitter widths), M=%.2f-%.2f. The ~%.0f MeV "
         "top-mass frame artifact (Remark S1) is a removable wrong-sign "
         "setup error, not an explanation",
         gap_mev, explained_sm_mev, unexplained_mev, z_gf, z_mw,
         m_gf, m_mw, abs(frame_shift_mev))
log.info("C29 NOTE: sin^2_eff is derived in this on-shell scheme; its "
         "OS/MS difference is not an independent M_W input (no double count).")

dump("mw_budget_results.json", {
    "mw_sm_GeV": mw_sm,
    "cdf_mw_GeV": CDF_MW,
    "cdf_total_unc_MeV": CDF_SIG * 1e3,
    "cdf_gap_MeV": gap_mev,
    "input_terms_MeV": terms_mev,
    "input_budget_quadrature_MeV": input_budget,
    "ew_truncation_MeV": ew_trunc_mev,
    "wrong_frame_ms_insertion_shift_MeV": frame_shift_mev,
    "pole_ms_1loop_factor": conv_1l,
    "conversion_1loop_residual_GeV": conv_resid_gev,
    "conversion_1loop_residual_MeV": conv_resid_mev,
    "explained_sm_quadrature_MeV": explained_sm_mev,
    "unexplained_MeV": unexplained_mev,
    "E_doc_MeV": e_doc_mev,
    "pull_z": z_mw,
    "mismatch_index_M": m_mw,
    "gfitter_theory_MeV": gfitter_theory_mev,
    "gfitter_E_doc_MeV": e_doc_gf,
    "gfitter_pull_z": z_gf,
    "gfitter_M": m_gf,
    "gfitter_prediction_GeV": gfitter_mw,
    "central_vs_gfitter_MeV": central_diff_mev,
    "remark_S1": "wrong-frame m_t(m_t) insertion and 1L-only conversion "
                 "residual are supplemental pedagogical illustrations",
    "formula": "Awramik et al. PRD 69, 053006 (2004), eqs (6)-(9); "
               "truncation eq (10)",
})
log.info("DONE verify_mw_budget")
