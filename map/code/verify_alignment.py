#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_alignment.py (C30) — alignment ledger and mismatch index for alpha_s.

All inputs are PUBLISHED central values and quoted uncertainties; this script
performs no refit. Sources (verified against the publications):

  Ledger A (same LEP thrust data, different published methods):
    Abbate, Fickinger, Hoang, Mateu & Stewart, PRD 83, 074021 (2011),
    Table 1 (collected O(alpha_s^3)-era thrust analyses) and their own
    N3LL + R-gap global-fit result. Envelope 0.1135-0.1240.
    Their eq. (3) scaling estimate: including the leading power correction
    shifts the extracted alpha_s by about -(9 +/- 3)% on identical data.

  Ledger B (same ALEPH tau spectral data, CIPT vs FOPT organization):
    Pich & Rodriguez-Sanchez, PRD 94, 034027 (2016):
      alpha_s(m_tau^2) CIPT 0.339, FOPT 0.319.
    Published evolved values: CIPT 0.1200 +/- 0.0015 (Pich, arXiv:1412.6326);
    FOPT 0.1185 (+0.0014/-0.0009) (Beneke & Jamin, JHEP 09 (2008) 044).
    PDG assigns half the CIPT-FOPT difference as a theory error.

  Ledger C (independent methods): thrust N3LL+R-gap 0.1135 +/- 0.0011 vs
    lattice FLAG 0.1184 +/- 0.0008 (PDG 2024 QCD review, eq. 9.23).
    PDG excludes the thrust result from the world average, citing concerns
    about its quoted uncertainties.

  Ledger D: electroweak-fit pre-average 0.1203 +/- 0.0028 vs world average
    0.1180 +/- 0.0009 (PDG 2024 QCD review, Table 9.1 / eq. 9.25).

Mismatch index (bounded reparametrization of the standard difference pull):
    Delta_app = |a_A - a_B|
    E_doc     = quadrature of quoted uncertainties (independent determinations)
                or the documented method components (same-data comparisons,
                where E_doc = Delta_app by construction)
    z         = Delta_app / E_doc          (standard pull of the difference)
    M         = max(0, 1 - E_doc / Delta_app) = max(0, 1 - 1/z)
M is the fraction of the apparent gap NOT accounted for by documented
components; equivalently the fraction beyond the 1-sigma documented width.
M=0 iff z<=1; M is monotone in z and bounded in [0,1). It is a diagnostic,
not a proof of new physics or of error, and not a cross-ledger ranking.

Ledger E (CDF II W mass, formal decomposition from verify_mw_budget.py):
    Delta_app = 78.1 MeV; E_doc = quadrature(input 3.7, EW trunc 4,
    CDF exp 9.4) = 10.9 MeV; z = 7.2; M = 0.86.
"""
import json
from pathlib import Path

import numpy as np

from sm_common import get_logger, dump

log = get_logger("verify_alignment")

# --- Ledger A: same thrust data, published method variants ----------------
THRUST = [
    ("NNLO + MC hadronization",        0.1240, 0.0034),
    ("NLL + MC hadronization (a)",     0.1224, 0.0039),
    ("NLL + MC hadronization (b)",     0.1172, 0.0051),
    ("N3LL + MC hadronization",        0.1172, 0.0021),
    ("NLL + analytic coupling model",  0.1164, 0.0028),
    ("N3LL + R-gap, global fit",       0.1135, 0.0011),
]
a_hi = max(v for _, v, _ in THRUST)
a_lo = min(v for _, v, _ in THRUST)
spreadA = a_hi - a_lo
spreadA_rel = spreadA / a_lo
log.info("Ledger A (same LEP thrust data): envelope %.4f-%.4f, "
         "Delta_app=%.4f (%.2f%% of the lowest value)", a_lo, a_hi,
         spreadA, spreadA_rel * 100)
log.info("Ledger A: all differences are published method choices "
         "(resummation order, hadronization treatment, mass/QED effects) "
         "on identical data -> mismatch index M=0 by construction")
MA = 0.0

# --- Ledger B: same ALEPH tau data, CIPT vs FOPT --------------------------
cipo_mtau, fopt_mtau = 0.339, 0.319
cipo_mz, cipo_mz_err = 0.1200, 0.0015
fopt_mz, fopt_mz_err = 0.1185, 0.0014  # asymmetric; use upper for budget
spreadB_mtau = (cipo_mtau - fopt_mtau) / fopt_mtau
spreadB = cipo_mz - fopt_mz
spreadB_rel = spreadB / fopt_mz
log.info("Ledger B (same ALEPH tau data): at m_tau CIPT %.3f vs FOPT %.3f "
         "(%.2f%%); evolved published values %.4f vs %.4f (%.2f%%)",
         cipo_mtau, fopt_mtau, spreadB_mtau * 100,
         cipo_mz, fopt_mz, spreadB_rel * 100)
log.info("Ledger B: purely perturbative-organization difference on the same "
         "data; PDG assigns half the difference as theory error -> M=0")
MB = 0.0

# --- Ledger C: thrust vs lattice (independent methods) --------------------
thrust, thrust_err = 0.1135, 0.0011
lattice, lattice_err = 0.1184, 0.0008
dC = abs(lattice - thrust)
eC = float(np.hypot(thrust_err, lattice_err))
MC = max(0.0, 1.0 - eC / dC)
zC = dC / eC
log.info("Ledger C (thrust R-gap vs lattice FLAG): Delta_app=%.4f (%.2f%%), "
         "quoted-error quadrature=%.4f, pull z=%.2f, M=%.3f",
         dC, dC / thrust * 100, eC, zC, MC)
log.info("Ledger C: PDG excludes the thrust result from the world average "
         "citing its quoted uncertainties; the residual is an open "
         "methodological issue (power-correction scheme, higher orders), "
         "not resolved here")

# --- Ledger D: electroweak fit vs world average ---------------------------
def diff_sigma(sig_a, sig_b, cov_ab=0.0):
    """Standard deviation of d = a - b with covariance Cov(a,b).

    Var(a-b) = Var(a) + Var(b) - 2 Cov(a,b). Independent determinations
    use cov_ab=0, reducing to quadrature. For same-data method variants
    the shared systematic covariance is large and method shifts are not
    sampling noise: those ledgers use E_doc = Delta_app instead.
    """
    return float(np.sqrt(sig_a**2 + sig_b**2 - 2.0 * cov_ab))

ew, ew_err = 0.1203, 0.0028
world, world_err = 0.1180, 0.0009
dD = abs(ew - world)
eD = diff_sigma(ew_err, world_err)
assert abs(eD - np.hypot(ew_err, world_err)) < 1e-15
MD = max(0.0, 1.0 - eD / dD)
zD = dD / eD
log.info("Ledger D (EW fit vs world average): Delta_app=%.4f (%.2f%%), "
         "quadrature=%.4f, pull z=%.2f -> M=%.3f (consistent within quoted "
         "errors)", dD, dD / world * 100, eD, zD, MD)

# --- Ledger E: CDF II W mass (formal decomposition, C29 output) -----------
mw = json.loads((Path(__file__).resolve().parent.parent / "outputs"
                 / "mw_budget_results.json").read_text())
dE = mw["cdf_gap_MeV"]
eE = mw["E_doc_MeV"]
zE = mw["pull_z"]
ME = mw["mismatch_index_M"]
eEg = mw["gfitter_E_doc_MeV"]
zEg = mw["gfitter_pull_z"]
MEg = mw["gfitter_M"]
log.info("Ledger E (CDF II W vs parametrized SM): Delta_app=%.1f MeV, "
         "E_doc=%.2f MeV, pull z=%.2f, M=%.3f; with published Gfitter "
         "total theory width 7.0 MeV: E_doc=%.2f, z=%.2f, M=%.3f; "
         "unexplained >= %.1f MeV; direct central within %.1f MeV of the "
         "independent Gfitter prediction",
         dE, eE, zE, ME, eEg, zEg, MEg, mw["unexplained_MeV"],
         abs(mw["central_vs_gfitter_MeV"]))

# --- residual scale anatomy (Figure 9, left) ------------------------------
residC_rel = (dC - eC) / thrust          # open residual, % of alpha_s
order_lo, order_hi = 0.0376, 0.0474      # alpha/pi and local 2L/1L ratio (C8)
pc_shift, pc_err = 0.09, 0.03            # Abbate eq.(3) scaling estimate
nll_to_rgap = (0.1172 - 0.1135) / 0.1135  # same-data order+scheme step
shape_1to2 = 0.01147                     # genuine SM 1L->2L max shift (C1)
log.info("residual anatomy: open thrust-lattice residual %.2f%% of alpha_s; "
         "one perturbative order %.2f-%.2f%%; power-correction shift "
         "%.0f+/-%.0f%%; same-data NLL+MC->N3LL+R-gap step %.2f%%; genuine "
         "1L->2L shape %.3f%%", residC_rel * 100, order_lo * 100,
         order_hi * 100, pc_shift * 100, pc_err * 100, nll_to_rgap * 100,
         shape_1to2 * 100)

# --- assertions (regression against the cited published values) -----------
assert abs(spreadA - 0.0105) < 1e-9
assert 0.09 < spreadA_rel < 0.10, f"thrust envelope {spreadA_rel:.4f}"
assert 0.06 < spreadB_mtau < 0.065, f"tau m_tau spread {spreadB_mtau:.4f}"
assert abs(spreadB - 0.0015) < 1e-9
assert 0.70 < MC < 0.75, f"Ledger C index {MC:.3f}"
assert 3.5 < zC < 3.7, f"Ledger C pull {zC:.2f}"
assert MD == 0.0, "Ledger D should be consistent within quoted errors"
assert zD < 1.0
assert 7.0 < zE < 7.4 and 0.85 < ME < 0.87, "Ledger E pull/index"
assert 6.4 < zEg < 6.9 and 0.83 < MEg < 0.87, "Ledger E Gfitter-width pull"
assert residC_rel < order_lo, "open residual should sit below one order"
assert residC_rel < pc_shift - pc_err, "residual below power-correction band"
for m in (MA, MB, MC, MD, ME):
    assert 0.0 <= m <= 1.0
log.info("C30 PASS: same-data spreads %.1f%% (thrust) and %.1f%% (tau at "
         "m_tau) are fully method-induced; thrust-lattice gap is a %.1f "
         "sigma pull (M=%.2f) whose open residual (%.1f%%) is below one "
         "perturbative order; EW-world gap has M=0; CDF II is a %.1f-%.1f "
         "sigma pull (M=%.2f-%.2f, direct/Gfitter widths)",
         spreadA_rel * 100, spreadB_mtau * 100, zC, MC,
         residC_rel * 100, min(zEg, zE), max(zEg, zE),
         min(MEg, ME), max(MEg, ME))

dump("alignment_results.json", {
    "thrust_variants": [
        {"method": m, "alpha_s": v, "err": e} for m, v, e in THRUST],
    "ledgerA": {"envelope": [a_lo, a_hi], "delta_app": spreadA,
                "rel_spread": spreadA_rel, "M": MA,
                "note": "same data; method-induced by construction"},
    "ledgerB": {"cipo_mtau": cipo_mtau, "fopt_mtau": fopt_mtau,
                "cipo_mz": cipo_mz, "fopt_mz": fopt_mz,
                "rel_spread_mtau": spreadB_mtau, "delta_app_mz": spreadB,
                "rel_spread_mz": spreadB_rel, "M": MB},
    "ledgerC": {"thrust": thrust, "lattice": lattice, "delta_app": dC,
                "E_doc": eC, "pull_z": zC, "M": MC},
    "ledgerD": {"ew": ew, "world": world, "delta_app": dD,
                "E_doc": eD, "pull_z": zD, "M": MD},
    "ledgerE": {"delta_app_MeV": dE, "E_doc_MeV": eE, "pull_z": zE, "M": ME,
                "E_doc_gfitter_MeV": eEg, "pull_z_gfitter": zEg,
                "M_gfitter": MEg,
                "gfitter_prediction_GeV": mw["gfitter_prediction_GeV"],
                "central_vs_gfitter_MeV": mw["central_vs_gfitter_MeV"],
                "unexplained_MeV": mw["unexplained_MeV"]},
    "residual_anatomy": {"open_residual_rel": residC_rel,
                         "one_order_rel": [order_lo, order_hi],
                         "power_correction_rel": [pc_shift - pc_err,
                                                  pc_shift + pc_err],
                         "nll_to_rgap_rel": nll_to_rgap,
                         "shape_1to2_rel": shape_1to2,
                         "envelope_rel": spreadA_rel},
    "index_definition": "z = Delta_app/E_doc; M = max(0, 1 - 1/z); "
                        "for a difference of two estimates "
                        "E_doc^2 = sigA^2 + sigB^2 - 2 Cov(A,B), reducing "
                        "to quadrature for independent determinations; "
                        "same-data method variants use E_doc = Delta_app "
                        "(documented method spread, not sampling noise); "
                        "M is a monotone bounded reparameterization of z, "
                        "never a compression: z and Delta are always "
                        "reported and the floor M=0 for z<=1 only removes "
                        "a negative explained fraction.",
})
log.info("DONE verify_alignment")
