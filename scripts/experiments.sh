#!/usr/bin/env bash
# Every run behind the report. Unattended on the GPU instance, inside tmux:
#   tmux new -d -s exp 'bash scripts/experiments.sh all 2>&1 | tee -a logs/pipeline.log'
# Single stages: smoke | bench | baselines | repro | tune | final | gpdl_hotspot | eval
#
# Finished runs (runs/<name>/train_summary.json) are skipped, so rerunning resumes.
# With AUTO_STOP=1 (default for 'all') the instance powers off when the script exits,
# on success or failure, so a lost laptop session never leaves a GPU billing.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LABEL=${LABEL:-any}
UNET_MINUTES=${UNET_MINUTES:-40}    # target wall time per U-Net run
GPDL_MINUTES=${GPDL_MINUTES:-240}   # FCN reproduction; 240 min covers the official 200k iterations on a T4
STATUS=logs/STATUS
mkdir -p logs runs results

status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }

train() {  # train <name> <args...>
  local name=$1; shift
  if [ -f "runs/$name/train_summary.json" ]; then status "skip $name (done)"; return; fi
  rm -rf "runs/$name"
  status "start $name"
  $PY -m src.train --label "$LABEL" --out "runs/$name" "$@" > "logs/$name.log" 2>&1
  status "done $name: $(tail -1 "logs/$name.log" | cut -c1-200)"
}

# Iterations that fit MINUTES at the measured speed, rounded to 1000, capped at CAP.
iters_for() {  # iters_for <model> <loss> <minutes> <cap>
  local f=logs/bench_$1.itps
  if [ ! -s "$f" ]; then
    $PY -m src.train --label "$LABEL" --model "$1" --loss "$2" --iters 1000 --eval_every 1000 \
      --out "runs/bench_$1" > "logs/bench_$1.log" 2>&1
    grep -oP '[0-9.]+(?= it/s)' "logs/bench_$1.log" | tail -1 > "$f"
  fi
  $PY -c "import sys; v=float(open('$f').read()); print(max(1000, min(int(v * 60 * $3) // 1000 * 1000, $4)))"
}

stage() {
  case $1 in
    smoke)
      if [ -f logs/smoke.ok ]; then status "skip smoke"; return; fi
      status "start smoke"
      bash scripts/smoke_test.sh > logs/smoke.log 2>&1
      touch logs/smoke.ok
      status "done smoke" ;;
    bench)
      status "bench unet $(iters_for unet wbce "$UNET_MINUTES" 30000) iters, gpdl $(iters_for gpdl mse "$GPDL_MINUTES" 200000) iters" ;;
    baselines)  # E1, E2
      for s in 0 1 2; do
        train logreg_s$s     --model logreg     --loss wbce --lr 1e-2 --iters 4000 --eval_every 500 --seed $s
        train logreg_ctx_s$s --model logreg_ctx --loss wbce --lr 1e-2 --iters 4000 --eval_every 500 --seed $s
      done ;;
    repro)  # E0: CircuitNet GPDL/FCN recipe (MSE, AdamW 2e-4, batch 16, cosine, flip)
      local it; it=$(iters_for gpdl mse "$GPDL_MINUTES" 200000)
      train gpdl_mse --model gpdl --loss mse --lr 2e-4 --iters "$it" --eval_every $((it / 5)) ;;
    tune)  # E4: chosen by dev PR-AUC only
      local it; it=$(iters_for unet wbce "$UNET_MINUTES" 30000)
      train tune_unet_wbce_lr1e-3  --model unet --loss wbce  --lr 1e-3 --iters "$it"
      train tune_unet_wbce_lr3e-4  --model unet --loss wbce  --lr 3e-4 --iters "$it"
      train tune_unet_focal_lr1e-3 --model unet --loss focal --lr 1e-3 --iters "$it" ;;
    final)  # E5: best tuning config is seed 0; two more seeds
      local it best loss lr; it=$(iters_for unet wbce "$UNET_MINUTES" 30000)
      read -r best loss lr < <($PY scripts/select_config.py runs/tune_unet_*)
      status "selected $best (loss $loss, lr $lr)"
      ln -sfn "$(basename "$best")" runs/unet_s0
      for s in 1 2; do
        train unet_s$s --model unet --loss "$loss" --lr "$lr" --iters "$it" --seed $s
      done ;;
    gpdl_hotspot)  # E6: GPDL architecture with the hotspot loss (separates architecture from loss)
      local it loss lr; it=$(iters_for unet wbce "$UNET_MINUTES" 30000)
      read -r _ loss lr < <($PY scripts/select_config.py runs/tune_unet_*)
      train gpdl_hotspot --model gpdl --loss "$loss" --lr "$lr" --iters "$it" ;;
    eval)
      status "start eval"
      $PY -m src.evaluate --label "$LABEL" runs/logreg_s{0,1,2} runs/logreg_ctx_s{0,1,2} runs/unet_s{0,1,2} \
        runs/gpdl_mse runs/gpdl_hotspot > logs/eval.log 2>&1
      $PY -m src.figures --runs logreg_s0 logreg_ctx_s0 unet_s0 gpdl_mse >> logs/eval.log 2>&1
      status "done eval" ;;
    *) echo "unknown stage $1"; exit 1 ;;
  esac
}

if [ "${1:?stage}" = all ]; then
  if [ "${AUTO_STOP:-1}" = 1 ]; then
    trap 'status "pipeline exit code $? - powering off"; sudo shutdown -h +1' EXIT
  fi
  status "pipeline start"
  # Main comparison first; the long FCN reproduction runs last.
  for s in smoke bench baselines tune final gpdl_hotspot repro eval; do stage $s; done
  status "PIPELINE COMPLETE"
else
  stage "$1"
fi
