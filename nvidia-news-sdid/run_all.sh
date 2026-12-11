#!/usr/bin/env bash
# Reproduces every number and figure in the paper from the data snapshot in data/.
# Steps 01 and 03 re-download data and are skipped unless you pass --refresh
# (GDELT only serves the last ~3 months, so a refresh after Feb 2027 will not match the snapshot).
set -euo pipefail
cd "$(dirname "$0")/code"
PY=${PYTHON:-python3}
if [[ "${1:-}" == "--refresh" ]]; then
  $PY 01_get_prices.py
  $PY 03_get_gdelt.py
fi
$PY 02_validate_prop99.py    # checks sdid.py against Arkhangelsky et al. (2021), Table 1
$PY 04_sdid_nvidia.py        # main estimates, event days, robustness  (~4 minutes)
$PY 05_news_tone.py          # GDELT coverage and tone
$PY 06_figures.py            # figures 2-7
$PY 07_descriptives.py       # donor-pool descriptives (Appendix Table A1)
