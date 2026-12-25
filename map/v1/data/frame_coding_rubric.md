# Frame-documentation coding rubric (C25)

Source text: PDG 2024 Review of Particle Physics, *Quantum Chromodynamics*,
Sec. 9.4 (`rpp2024-rev-qcd.pdf`, Table 9.1 and the accompanying text),
restricted to the 36 entries that enter the world average of
$\alpha_s(M_Z)$ (the same 36 rows as `data/pdg2024_alpha_s_entries.csv`).

Coding rule: a field is coded **1** only if the Review text states the value
for that determination; otherwise **0**. "Not stated" is 0. Code only from the
Review text, not from the primary paper. Every 1 in
`data/frame_census_coding.csv` has its supporting Review sentence recorded
there and tabulated in Table S2 of the Supplemental Material.

| Field | Column | Question |
|---|---|---|
| F6 | `order_stated` | Is the perturbative order (NLO, NNLO, N3LO, N4LO) stated? |
| F5/F6 | `nonpert_stated` | Is the resummation or nonperturbative treatment named (e.g. thrust renormalon, hadronisation model, Borel resummation)? |
| F3 | `mass_scheme_stated` | Is the heavy-quark mass scheme/definition stated (e.g. $\overline{\rm MS}$ mass, pole mass, hybrid)? |
| F5 | `scale_evolution_stated` | Is the scale and/or flavour-evolution path stated? |
| F9 | `continuation_stated` | Is the analytic-continuation prescription stated (FOPT vs CIPT for $\tau$; contour for $e^+e^-$)? |

## Blind recode (for an independent second coder)

1. Open `data/frame_recode_sheet_BLANK.csv` (36 rows, five empty 0/1 columns).
2. Fill it from the PDG Review text only, without opening
   `data/frame_census_coding.csv`.
3. From this directory run

   ```
   python3 code/coding_agreement.py data/frame_recode_sheet_BLANK.csv
   ```

   It prints per-field agreement (of 36), overall agreement, and Cohen's
   kappa over the 36 x 5 binary decisions. The script refuses to run on a
   blank sheet.

The blind recode sheet was filled blind to the 0/1 columns by an AI assistant
(Doubao) using this rubric (v1.0) and the recorded Review notes: agreement
172/180 (95.6%), Cohen's kappa 0.88 (archived in
`data/frame_recode_sheet_AISECOND_v1p0.csv`). A human blind recode by W.H./W.Z.
into `data/frame_recode_sheet_BLANK.csv` remains desirable (manuscript
limitation (iv)).

## Rubric v1.1 — boundary rulings (added after the blind recode)

Three tie-break rules make the two boundary cases explicit; they were written down
after the blind recode, so the v1.1 agreement (180/180) is a consistency check of
the rules, not a second independent estimate.

- **R1 (sub-field statements).** A statement the Review makes for a whole sub-field
  applies to every entry in that sub-field (e.g. "Based on complete N3LO predictions
  ... analyses of the tau hadronic decay width" applies to T1, T2, T3, T5; T4 comes
  from the Electroweak review and is not covered).
- **R2 (series treatment).** Naming the perturbative-series treatment (FOPT or CIPT
  expansions, which the Review presents as its choice of non-perturbative treatment)
  is coded in `nonpert_stated`; FOPT/CIPT also remains coded in `continuation_stated`.
- **R3 (mass statements).** A renormalon-free mass combination used as an input is a
  mass-scheme statement (`mass_scheme_stated`), not a named non-perturbative
  treatment: Q2 has `nonpert_stated = 0`.

`data/frame_recode_sheet_AISECOND.csv` now carries the v1.1 values (with a `note_v1.1`
column recording each change); under v1.1 the recode agrees with the primary coding
on 180/180 decisions.