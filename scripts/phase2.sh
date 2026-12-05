#!/usr/bin/env bash
# Phase 2: training recipe -> architecture -> input features -> data scaling -> final seeds
# -> few-shot adaptation -> leave-one-design-out -> extra seeds -> evaluation. Each stage picks the
# previous winner by dev PR-AUC (nvdla-large) only; the test designs are evaluated once, in the eval stage.
#
#   tmux new -d -s p2 'bash scripts/phase2.sh all 2>&1 | tee -a logs/phase2.log'
#   bash scripts/phase2.sh repro        (single stage)
#
# Several instances can run 'all' at once when runs/, results/ and logs/ are on a shared filesystem
# (scripts/mount_shared.sh). Each run is claimed with an atomic mkdir; a host that reaches a run claimed
# by a live host waits for it, so every stage still sees all of its runs before selecting. A claim whose
# directory has not been touched for STALE_MIN minutes (dead host) is taken over.
# MAIN=1 marks the instance that writes the report tables at the end.
#
# Finished runs (runs/<name>/train_summary.json) are skipped, so rerunning resumes.
# 'all' powers the instance off when it exits (AUTO_STOP=0 to disable).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ITERS=${ITERS:-16000}
COMMON="--loss wbce --lr 3e-4 --iters $ITERS --eval_every 500 --patience 12"
LR_COMMON="--loss wbce --lr 1e-2 --iters 4000 --eval_every 500"
ALL_FAMS=(RISCY RISCY-FPU nvdla-small Vortex-small nvdla-large zero-riscy openc910-1 Vortex-large)
STATUS=logs/STATUS2
HOST=$(hostname)
mkdir -p logs runs results results/lodo results/majority results/adapt results/.claims

status() { echo "$(date -u +%FT%TZ) [$HOST] $*" | tee -a "$STATUS"; }
note() { [ "${PASS:-wait}" = claim ] || status "$@"; }   # stage summaries, once the stage is complete

claim() {  # claim <dir>: succeeds for exactly one host
  mkdir "$1" 2>/dev/null && echo "$HOST" > "$1/.claim"
}

wait_or_take() {  # wait_or_take <dir> <done file> <stale minutes>: 0 = this host must now do the work
  local d=$1 f=$2 stale=$3 owner
  while [ ! -f "$d/$f" ]; do
    owner=$(cat "$d/.claim" 2>/dev/null || true)
    [ -f "$d/.pinned" ] || if [ "$owner" = "$HOST" ] || [ -z "$(find "$d" -mmin "-$stale" -print -quit 2>/dev/null)" ]; then
      status "taking over $d (claimed by ${owner:-nobody})"
      rm -rf "$d"
      claim "$d" && return 0
    fi
    sleep 60
  done
  return 1
}

train() {  # train <name> <args...>
  local name=$1 d=runs/$1; shift
  [ -f "$d/train_summary.json" ] && return
  # Pass 'claim' skips runs other hosts hold; pass 'wait' then waits for them (the stage barrier).
  if ! claim "$d"; then
    [ "${PASS:-wait}" = claim ] && return 0
    wait_or_take "$d" train_summary.json "${STALE_MIN:-20}" || return 0
  fi
  status "start $name"
  $PY -m src.train --out "$d" "$@" > "logs/$name.log" 2>&1
  status "done $name: $(grep -o "'best_dev_pr_auc': [-0-9.]*" "logs/$name.log" | tail -1)"
}

# Winners are picked among the seed-0 runs only; the _s1/_s2 replicas come later and must not change them.
best() { $PY scripts/best_run.py $(printf '%s\n' $@ | grep -vE '_s[12]$') 2>>logs/selection.log; }
flags() { $PY scripts/flags.py "$@"; }
link() { [ -e "runs/$2" ] || ln -sfn "$(basename "$1")" "runs/$2"; }   # link <run dir> <alias>

# Winners of earlier stages, recomputed from finished runs so any stage can be rerun alone.
recipe() { flags "$(best runs/p2r_*)" aug sampler wd dropout loss lr; }
arch_run() { best runs/p2r_* runs/p2a_*; }
arch() { flags "$(arch_run)" model pretrained depth base lr; }
feat_run() { best "$(arch_run)" runs/p2f_f7 runs/p2f_f11 runs/p2f_f3egr; }
feat() { flags "$(feat_run)" channels; }
best_cfg() { echo "$(arch) $(recipe) $(feat)"; }
lodo_iters() {  # iterations for runs without a dev set: the winner's best iteration, rounded up
  $PY -c "import json,math; s=json.load(open('$(feat_run)/train_summary.json')); print(max(3000, math.ceil(s['best_iter']/1000)*1000))"
}

stage() {
  case $1 in
    check)  # the packed data must match the official split exactly (a truncated download drops layouts)
      [ "${PASS:-wait}" = claim ] && return 0
      $PY -m src.eda > logs/eda2.log 2>&1
      grep -q "^train: 6790 layouts used" logs/eda2.log && grep -q "^test: 3544 layouts used" logs/eda2.log \
        || { status "data check FAILED: $(grep layouts logs/eda2.log | tr '\n' ' ')"; exit 1; }
      status "data check ok" ;;
    recipe)  # R: regularization and sampling for design shift (U-Net, CircuitNet inputs)
      local b="--model unet --channels f3 $COMMON"
      train p2r_base            $b
      train p2r_d4              $b --aug d4
      train p2r_fam             $b --sampler family
      train p2r_sqrt            $b --sampler sqrt
      train p2r_d4_fam          $b --aug d4 --sampler family
      train p2r_d4_sqrt         $b --aug d4 --sampler sqrt
      train p2r_d4_fam_wd       $b --aug d4 --sampler family --wd 0.05
      train p2r_d4_fam_drop     $b --aug d4 --sampler family --dropout 0.3
      train p2r_d4_fam_dice     $b --aug d4 --sampler family --loss dice
      train p2r_d4_fam_focal    $b --aug d4 --sampler family --loss focal
      # D4 and balanced sampling lost to the baseline, so the regularizers are also tried on the baseline.
      train p2r_wd              $b --wd 0.05
      train p2r_drop            $b --dropout 0.3
      train p2r_dice            $b --loss dice
      train p2r_focal           $b --loss focal
      train p2r_lr1e-3          $b --lr 1e-3
      note "recipe winner: $(best runs/p2r_*) -> $(recipe)"
      # Later stages were trained with the previous winner: redo them if it changed.
      if [ "${MAIN:-0}" = 1 ] && [ -f logs/recipe.txt ] && [ "$(recipe)" != "$(cat logs/recipe.txt)" ]; then
        status "recipe changed: removing stale later-stage runs"
        rm -rf runs/p2a_* runs/p2f_* runs/p2d_* runs/p2final_* runs/p2t_* runs/p2l_*
      fi
      [ "${MAIN:-0}" = 1 ] && recipe > logs/recipe.txt
      true ;;
    arch)  # A: capacity, receptive field, pretrained encoders, transformer
      local r b; r=$(recipe); b="--channels f3 $COMMON $r"
      train p2a_unet_d2         --model unet --depth 2 $b
      train p2a_unet_d3         --model unet --depth 3 $b
      train p2a_unet_d5         --model unet --depth 5 $b
      train p2a_unet_b16        --model unet --base 16 $b
      train p2a_unet_b64        --model unet --base 64 $b
      train p2a_gpdl            --model gpdl $b
      train p2a_unet_r34        --model unet_r34 $b
      train p2a_unet_r34_pre    --model unet_r34 --pretrained $b
      train p2a_deeplab_r34_pre --model deeplab_r34 --pretrained $b
      train p2a_segformer_b2    --model segformer_b2 $b
      train p2a_segformer_b2_pre --model segformer_b2 --pretrained $b
      train p2a_segformer_b2_pre_lr1e-4 --model segformer_b2 --pretrained $b --lr 1e-4
      note "arch winner: $(arch_run) -> $(arch)" ;;
    features)  # F: which physical inputs matter; learned models vs. linear models vs. no learning
      local c; c="$COMMON $(recipe) $(arch)"
      train p2f_f7              $c --channels f7
      train p2f_f11             $c --channels f11
      train p2f_f3egr           $c --channels f3egr
      train p2f_egr             $c --channels egr
      train p2f_no_macro        $c --channels 1,2
      train p2f_no_rudy         $c --channels 0,2
      train p2f_no_rudypin      $c --channels 0,1
      for f in f7 f11; do
        train p2f_logreg_$f     --model logreg --channels $f $LR_COMMON
        train p2f_logregctx_$f  --model logreg_ctx --channels $f $LR_COMMON
      done
      # No learning at all: the raw estimate is the score.
      train p2h_rudy            --model heuristic --channels 1 --loss wbce --iters 0
      train p2h_rudy_pin        --model heuristic --channels 2 --loss wbce --iters 0
      train p2h_egr_overflow    --model heuristic --channels 7,8 --loss wbce --iters 0
      train p2h_egr_util        --model heuristic --channels 9,10 --loss wbce --iters 0
      note "feature winner: $(feat_run) -> $(feat)" ;;
    scaling)  # D: does design diversity or layout count drive generalization?
      local c; c="$COMMON $(best_cfg)"
      train p2d_riscy           $c --train_fams RISCY
      train p2d_riscy_fpu       $c --train_fams RISCY RISCY-FPU
      train p2d_riscy_fpu_nvs   $c --train_fams RISCY RISCY-FPU nvdla-small
      train p2d_small_only      $c --train_fams nvdla-small Vortex-small
      for fr in 0.02 0.1 0.3; do
        train p2d_frac$fr       $c --train_frac $fr
      done ;;
    final)  # 3 seeds of the winner, of the best CircuitNet-input (f3) model, and of the placement-only (f7) model
      local c f3 f7; c="$COMMON $(best_cfg)"
      f3="$COMMON $(recipe) $(arch) --channels f3"
      f7="$COMMON $(recipe) $(arch) --channels f7"
      link "$(feat_run)" p2final_best_s0
      link "$(arch_run)" p2final_f3_s0
      link runs/p2f_f7 p2final_f7_s0
      for s in 1 2; do
        train p2final_best_s$s  $c --seed $s
        train p2final_f3_s$s    $f3 --seed $s
        train p2final_f7_s$s    $f7 --seed $s
        train gpdl_hotspot_s$s  $(flags runs/gpdl_hotspot all) --seed $s
      done ;;
    adapt)  # T: few-shot adaptation: fine-tune the final model on the first k routed layouts of a test design
      local c; c="$(recipe) $(arch) $(feat) --lr 1e-4 --iters 1000 --eval_every 250 --select last"
      for h in zero-riscy openc910-1 Vortex-large; do
        for k in 1 4 16; do
          train p2t_${h}_k$k --init runs/p2final_best_s0/best.pt $c --train_fams "$h" --train_n $k --test_fams "$h"
        done
      done ;;
    lodo)  # L: leave one design out; fixed iteration budget, no checkpoint selection on the held-out design
      local it c f3; it=$(lodo_iters)
      c="$(best_cfg) --iters $it --eval_every 1000 --select last"
      f3="$(recipe) $(arch) --channels f3 --iters $it --eval_every 1000 --select last"
      note "lodo: $it iterations"
      for h in "${ALL_FAMS[@]}"; do
        local rest=(); for f in "${ALL_FAMS[@]}"; do [ "$f" != "$h" ] && rest+=("$f"); done
        train p2l_best_$h       $c --train_fams "${rest[@]}" --dev_fams "$h" --test_fams "$h"
        train p2l_f3_$h         $f3 --train_fams "${rest[@]}" --dev_fams "$h" --test_fams "$h"
        train p2l_logreg_$h     --model logreg $(feat) $LR_COMMON --select last \
                                --train_fams "${rest[@]}" --dev_fams "$h" --test_fams "$h"
      done ;;
    seeds)  # two more seeds of every single-seed ablation run, for mean +- std in the ablation tables
      local r n
      for r in runs/p2r_base runs/p2r_d4 runs/p2r_fam runs/p2r_sqrt runs/p2r_wd runs/p2r_drop runs/p2r_dice \
               runs/p2r_focal runs/p2r_lr1e-3 runs/p2a_* runs/p2f_f7 runs/p2f_f11 runs/p2f_f3egr runs/p2f_egr \
               runs/p2f_no_macro runs/p2f_no_rudy runs/p2f_no_rudypin runs/p2d_*; do
        n=$(basename "$r")
        case $n in *_s[0-9]) continue ;; esac
        [ -f "$r/train_summary.json" ] || continue
        for s in 1 2; do train "${n}_s$s" $(flags "$r" all) --seed $s; done
      done ;;
    repro)  # E0: two more seeds of the CircuitNet GPDL/FCN reproduction (about 2 GPU-h each)
      for s in 1 2; do
        train gpdl_mse_s$s --model gpdl --loss mse --lr 2e-4 --iters 200000 --eval_every 40000 --seed $s
      done ;;
    reg)  # P3: the f11 model peaks within ~2k iterations, so retune regularization on it (3 seeds each)
      local c; c="$COMMON $(best_cfg)"
      for s in 0 1 2; do
        local sfx=""; [ $s = 0 ] || sfx="_s$s"
        train p3r_drop$sfx    $c --dropout 0.3 --seed $s
        train p3r_wd$sfx      $c --wd 0.05 --seed $s
        train p3r_lr1e-4$sfx  $c --lr 1e-4 --seed $s
        train p3r_d4$sfx      $c --aug d4 --seed $s
        train p3r_sqrt$sfx    $c --sampler sqrt --seed $s
        train p3r_dice$sfx    $c --loss dice --seed $s
      done ;;
    adapt2)  # P3: few-shot adaptation with replay of the official training layouts (half of each batch)
      local c; c="$(recipe) $(arch) $(feat) --lr 1e-4 --iters 1000 --eval_every 250 --select last --replay 0.5"
      for h in zero-riscy openc910-1 Vortex-large; do
        for k in 1 4 16; do
          train p3t_${h}_k$k --init runs/p2final_best_s0/best.pt $c --train_fams "$h" --train_n $k --test_fams "$h"
        done
      done ;;
    eval)  # one claimed unit per evaluate call, shared across hosts; then MAIN writes the tables
      [ "${PASS:-wait}" = claim ] && return 0   # eval has its own claim and wait passes below
      local units=() r n h u d
      for r in runs/*/; do
        r=${r%/}; n=$(basename "$r")
        case $n in bench_*|smoke_*|p2l_*|p2t_*|p3t_*) continue ;; esac
        [ -f "$r/train_summary.json" ] && units+=("$n|$r --skip_done")
      done
      units+=("ens_best|runs/p2final_best_s0 runs/p2final_best_s1 runs/p2final_best_s2 --ensemble ens_best")
      units+=("ens_best_tta|runs/p2final_best_s0 runs/p2final_best_s1 runs/p2final_best_s2 --ensemble ens_best --tta")
      units+=("best_tta|runs/p2final_best_s0 --tta")
      units+=("ens_best_ttaflip|runs/p2final_best_s0 runs/p2final_best_s1 runs/p2final_best_s2 --ensemble ens_best --tta hflip")
      units+=("majority|runs/p2final_best_s0 runs/p2final_best_s1 runs/p2final_best_s2 runs/p2final_f3_s0 runs/p2final_f3_s1 runs/p2final_f3_s2 runs/logreg_s0 runs/logreg_ctx_s0 runs/unet_s0 --label majority --out results/majority")
      for h in "${ALL_FAMS[@]}"; do
        units+=("lodo_$h|$(ls -d runs/p2l_*_"$h" 2>/dev/null | tr '\n' ' ' || true) --dev_fams $h --test_fams $h --out results/lodo")
      done
      # Adaptation: every k is scored on the same layouts (those not among the first 16).
      for h in zero-riscy openc910-1 Vortex-large; do
        units+=("adapt_$h|runs/p2final_best_s0 runs/p2t_${h}_k1 runs/p2t_${h}_k4 runs/p2t_${h}_k16 --test_fams $h --exclude_from runs/p2t_${h}_k16 --out results/adapt/$h")
        [ -f "runs/p3t_${h}_k16/train_summary.json" ] && units+=("adapt_replay_$h|runs/p3t_${h}_k1 runs/p3t_${h}_k4 runs/p3t_${h}_k16 --test_fams $h --exclude_from runs/p2t_${h}_k16 --out results/adapt_replay/$h")
      done
      status "eval: ${#units[@]} units"
      for pass in claim wait; do
        for u in "${units[@]}"; do
          n=${u%%|*}; d=results/.claims/$n
          [ -f "$d/done" ] && continue
          if [ $pass = claim ]; then claim "$d" || continue
          else wait_or_take "$d" done 90 || continue; fi
          # shellcheck disable=SC2086
          $PY -m src.evaluate ${u#*|} >> "logs/eval_$n.log" 2>&1 && touch "$d/done" || status "eval $n FAILED"
        done
      done
      if [ "${MAIN:-0}" = 1 ]; then
        $PY -m src.figures --runs logreg_s0 logreg_ctx_s0 p2final_best_s0 gpdl_mse > logs/figures.log 2>&1
        $PY -m src.report > logs/report.log 2>&1
      fi
      status "done eval" ;;
    *) echo "unknown stage $1"; exit 1 ;;
  esac
}

if [ "${1:?stage}" = all ]; then
  if [ "${AUTO_STOP:-1}" = 1 ]; then
    trap 'status "phase2 exit code $? - powering off"; sudo shutdown -h +1' EXIT
  fi
  status "phase2 start"
  # Not 's': stage bodies loop over seeds with a global $s.
  for stg in ${STAGES:-check recipe arch features scaling final adapt lodo seeds repro eval}; do
    PASS=claim stage "$stg"
    PASS=wait stage "$stg"
  done
  status "PHASE2 COMPLETE"
else
  stage "$1"
fi
