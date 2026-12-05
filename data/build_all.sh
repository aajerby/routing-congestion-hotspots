#!/usr/bin/env bash
# Download and pack every family, one at a time, deleting raw maps once packed (raw is ~7x the
# tarball size, about 180 GB in total). Family i downloads while i-1 is packed.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=${RAW:-/opt/dlami/nvme/raw}   # instance-local NVMe on g5; raw maps are ~7x the tarballs
OUT=${CN_DATA:-$HOME/data/full}
FAMS=(nvdla-large zero-riscy RISCY RISCY-FPU openc910-1 Vortex-large nvdla-small Vortex-small)

pack() {
  .venv/bin/python data/preprocess.py --raw "$RAW" --out "$OUT" --families "$1"
  rm -rf "${RAW:?}/$1"
}

prev=""
for fam in "${FAMS[@]}"; do
  RAW=$RAW bash data/download.sh "$fam" &
  dl=$!
  [ -n "$prev" ] && pack "$prev"
  wait $dl
  prev=$fam
done
pack "$prev"
du -sh "$OUT"/*
df -h /
echo BUILD DONE
