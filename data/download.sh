#!/usr/bin/env bash
# Stream the CircuitNet-N14 routability tarballs (25.5 GB) from Hugging Face and keep only
# the maps this project uses (11 input maps, GR overflow labels, DRC_all).
# Run on the instance: bash data/download.sh [family ...]
set -euo pipefail

RAW=${RAW:-$HOME/data/raw_full}
BASE=https://huggingface.co/datasets/CircuitNet/CircuitNet/resolve/main/CircuitNet-N14/routability_features
FAMILIES=("$@")
if [ ${#FAMILIES[@]} -eq 0 ]; then
  FAMILIES=(Vortex-small nvdla-small Vortex-large openc910-1 nvdla-large zero-riscy RISCY RISCY-FPU)
fi
mkdir -p "$RAW"

fetch() {
  local fam=$1
  if [ -f "$RAW/.done_$fam" ]; then
    echo "skip $fam"
    return
  fi
  local t0=$SECONDS attempt
  # A dropped HTTP/2 stream truncates the archive without curl retrying, so retry the whole family.
  for attempt in 1 2 3 4; do
    rm -rf "${RAW:?}/$fam"
    if curl -fsSL --retry 5 "$BASE/$fam.tar.gz" | pigz -dc | tar -x -C "$RAW" \
      --wildcards --wildcards-match-slash \
      '*/macro_region/*' '*/cell_density/*' '*/RUDY/RUDY*/*' '*/congestion_eGR_*/*' \
      '*/congestion_GR_horizontal_overflow/*' '*/congestion_GR_vertical_overflow/*' '*/DRC/DRC_all/*'; then
      touch "$RAW/.done_$fam"
      echo "done $fam in $((SECONDS - t0)) s"
      return 0
    fi
    echo "download of $fam failed (attempt $attempt)" >&2
    sleep 15
  done
  return 1
}
export -f fetch
export RAW BASE

printf '%s\n' "${FAMILIES[@]}" | xargs -P 4 -I{} bash -c 'set -o pipefail; fetch {}'
du -sh "$RAW"/* 2>/dev/null || true
