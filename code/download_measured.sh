#!/usr/bin/env bash
# Download the open 1-min rain data used in the check against measurements (Section 4.8 of the paper)
# and parse them into data/measured/*.npz.   Usage: bash download_measured.sh [RAW_DIR]
#   NOAA NCEI ASOS 1-min page 2 (public domain): San Juan TJSJ, Guam PGUM, Miami KMIA, 2000-2025
#   INPE/CPTEC processed disdrometer files at ATTO, Amazonas (CC BY 4.0): RD-80 and Parsivel2
# About 0.5 GB of raw files; the parsed series in data/measured/ are included with the code.
set -euo pipefail
cd "$(dirname "$0")"
RAW=${1:-../raw_measured}
mkdir -p "$RAW/asos" "$RAW/inpe"
A=https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg2/access
for st in TJSJ PGUM KMIA; do for y in $(seq 2000 2025); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  f=asos-1min-pg2-$st-$y$m.dat
  [ -s "$RAW/asos/$f.gz" ] && continue
  code=$(curl -s -o "$RAW/asos/$f" -w '%{http_code}' --retry 3 "$A/$y/$m/$f" || true)
  if [ "$code" = "200" ]; then gzip -f "$RAW/asos/$f"; else rm -f "$RAW/asos/$f"; fi
done; done; done
B=https://ftp.cptec.inpe.br/rainfall/disdrometers/processed
for ds in rd80_atto_amazon_campina parsivel_atto_amazon_campina; do
  mkdir -p "$RAW/inpe/$ds"
  curl -s "$B/$ds/" | grep -o "href=\"${ds}[^\"]*\"" | cut -d'"' -f2 | sort -u > "$RAW/inpe/$ds/list.txt"
  ( cd "$RAW/inpe/$ds" && xargs -P 8 -I{} sh -c "[ -s {} ] || curl -s --retry 3 -o {} $B/$ds/{}" < list.txt )
done
python3 measured.py "$RAW/asos" "$RAW/inpe"
