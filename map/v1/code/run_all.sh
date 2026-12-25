#!/usr/bin/env bash
# run_all.sh -- regenerate every v2 number, table and figure; logs in ../logs
set -eo pipefail
cd "$(dirname "$0")"
rm -f ../logs/*.log
python3 verify_frame_average.py 2>&1 | tee ../logs/verify_frame_average.log
python3 verify_frame_census.py  2>&1 | tee ../logs/verify_frame_census.log
python3 theory_covariance.py    2>&1 | tee ../logs/theory_covariance.log
python3 make_theorycov_figure.py 2>&1 | tee ../logs/make_theorycov_figure.log
python3 lattice_covariance.py    2>&1 | tee ../logs/lattice_covariance.log
python3 partition_sensitivity.py 2>&1 | tee ../logs/partition_sensitivity.log
python3 pdg2026_replication.py   2>&1 | tee ../logs/pdg2026_replication.log
python3 event_shape_rawfit.py    2>&1 | tee ../logs/event_shape_rawfit.log
python3 theory_frame_audit.py   2>&1 | tee ../logs/theory_frame_audit.log
python3 floor_structure.py      2>&1 | tee ../logs/floor_structure.log
python3 correlation_bracket.py  2>&1 | tee ../logs/correlation_bracket.log
python3 finite_spread_equicorr.py 2>&1 | tee ../logs/finite_spread_equicorr.log
python3 correlation_boundaries.py 2>&1 | tee ../logs/correlation_boundaries.log
python3 frame_covariance_general.py 2>&1 | tee ../logs/frame_covariance_general.log
python3 make_2026_figure.py       2>&1 | tee ../logs/make_2026_figure.log
python3 make_rawfit_figure.py    2>&1 | tee ../logs/make_rawfit_figure.log
python3 make_frame_audit_figure.py 2>&1 | tee ../logs/make_frame_audit_figure.log
python3 make_tables.py          2>&1 | tee ../logs/make_tables.log
python3 make_v2_figures.py      2>&1 | tee ../logs/make_v2_figures.log
python3 make_v2_hero3d.py       2>&1 | tee ../logs/make_v2_hero3d.log
echo "run end $(date -Iseconds)" | tee -a ../logs/run_all.log
