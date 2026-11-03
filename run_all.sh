#!/usr/bin/env bash
# Reproduces every result and figure. Needs ECoG_Handpose.mat in this folder.
set -euo pipefail
test -f ECoG_Handpose.mat || { echo "ECoG_Handpose.mat not found; see Data in the README." >&2; exit 1; }
for c in 0 1 2; do python experiments/exp0_reproduce.py config "$c"; done
python experiments/exp0_reproduce.py nested
python experiments/exp0_reproduce.py summary
python experiments/exp0b_10mm.py
python experiments/exp1_decimation.py
python experiments/exp1b_lmp_fusion.py
python experiments/exp2_glove.py
python experiments/make_figures.py
