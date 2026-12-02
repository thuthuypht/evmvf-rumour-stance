#!/usr/bin/env bash
# Regenerate derived statistics and all manuscript figures (600 dpi PNG + LZW TIFF) from the released results.
# Run from the repository root:  bash analysis/make_figures.sh
set -euo pipefail
mkdir -p derived figures
python3 analysis/analyze.py results/P1_event_cv derived          # ensemble metrics, reliability, risk-coverage, per-event, platform
python3 analysis/derive_axiom_reliability.py > /dev/null         # per-chain firing counts and accuracy
for f in fig_arch2 fig_kg2 fig_main fig_forest fig_onto fig_calconf fig_robust; do
  python3 analysis/$f.py
done
python3 - <<'PY'
from PIL import Image; import glob
for p in sorted(glob.glob('figures/F*.png')):
    im = Image.open(p).convert('RGB'); im.save(p[:-4] + '.tif', dpi=(600, 600), compression='tiff_lzw')
    print(p, im.size)
PY
