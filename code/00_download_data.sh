#!/usr/bin/env bash
# Re-downloads the two large raw datasets that are not stored in the repository
# (Census SAHIE, ~155 MB; BLS QCEW, ~100 MB after extraction). Run from the repo root:
#   bash code/00_download_data.sh
set -euo pipefail
UA="Mozilla/5.0 (academic research data download)"
mkdir -p data/raw/sahie data/raw/qcew

# Census Small Area Health Insurance Estimates, 2008-2023
for y in $(seq 2008 2023); do
  f=data/raw/sahie/sahie-$y-csv.zip
  [ -s "$f" ] || curl -sfL -A "$UA" -o "$f" \
    "https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-$y-csv.zip"
done

# BLS QCEW annual county data: 2014+ via the QCEW open-data API (one file per industry)
for y in $(seq 2014 2023); do
  for ind in 10 62; do
    f=data/raw/qcew/qcew_${y}_ind${ind}.csv
    [ -s "$f" ] || curl -sfL -A "$UA" -o "$f" "https://data.bls.gov/cew/data/api/$y/a/industry/$ind.csv"
  done
done

# 2008-2013 are only in the bulk "annual by industry" zips (~150 MB each); keep only the two industries we use
for y in $(seq 2008 2013); do
  d=data/raw/qcew/bulk_$y
  if [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
    curl -sfL -A "$UA" -o "data/raw/qcew/tmp_$y.zip" \
      "https://data.bls.gov/cew/data/files/$y/csv/${y}_annual_by_industry.zip"
    unzip -o -j "data/raw/qcew/tmp_$y.zip" "*.annual 10 *" "*.annual 62 *" -d "$d" > /dev/null
    rm -f "data/raw/qcew/tmp_$y.zip"
  fi
done
echo "Done. Now run: python code/01_build_panel.py"
