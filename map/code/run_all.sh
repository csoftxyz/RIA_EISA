#!/usr/bin/env bash
# run_all.sh — reproduce every number and figure in the frame-audit paper.
# Usage: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs ../outputs ../figures
rm -f ../logs/*.log
echo "run start: $(date -Is)" | tee ../logs/run_all.log
for s in verify_running verify_loops verify_frames verify_invariants verify_scale_variation verify_error_budget verify_residue_convergence verify_qcd_threshold verify_closed_form verify_mw_budget verify_alignment; do
  echo "=== ${s} ===" | tee -a ../logs/run_all.log
  python3 "${s}.py" 2>&1 | tee -a "../logs/${s}.stdout.log"
done
echo "=== make_figures ===" | tee -a ../logs/run_all.log
python3 make_figures.py 2>&1 | tee -a ../logs/make_figures.stdout.log
echo "=== make_figures_3d ===" | tee -a ../logs/run_all.log
python3 make_figures_3d.py 2>&1 | tee -a ../logs/make_figures_3d.stdout.log
echo "=== make_hero_figure ===" | tee -a ../logs/run_all.log
python3 make_hero_figure.py 2>&1 | tee -a ../logs/make_hero_figure.stdout.log
echo "=== make_alignment_figures ===" | tee -a ../logs/run_all.log
python3 make_alignment_figures.py 2>&1 | tee -a ../logs/make_alignment_figures.stdout.log
echo "run end: $(date -Is)" | tee -a ../logs/run_all.log
echo "ALL OK"
