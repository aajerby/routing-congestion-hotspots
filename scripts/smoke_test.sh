#!/usr/bin/env bash
# End-to-end check of every training and evaluation option on two small packed families,
# before spending GPU time on the full runs. Needs ~/data/full/{Vortex-small,nvdla-large}
# (bash data/build_all.sh, or data/download.sh + data/preprocess.py for those two).
set -euo pipefail
export CN_SPLITS='{"train": ["Vortex-small"], "dev": ["nvdla-large"], "test": ["Vortex-small"]}'
PY=.venv/bin/python
T="--iters 100 --eval_every 50"
rm -rf runs/smoke_* results/smoke

$PY -m tests.test_metrics
$PY -m src.train --out runs/smoke_logreg      --model logreg --loss wbce $T
$PY -m src.train --out runs/smoke_logregctx   --model logreg_ctx --loss wbce --channels f7 $T
$PY -m src.train --out runs/smoke_unet        --model unet --loss wbce --aug d4 --sampler family --channels f11 $T
$PY -m src.train --out runs/smoke_unet_dice   --model unet --loss dice --depth 3 --dropout 0.3 --wd 0.05 --sampler sqrt $T
$PY -m src.train --out runs/smoke_unet_focal  --model unet --loss focal --channels 1,2 --patience 1 $T
$PY -m src.train --out runs/smoke_r34         --model unet_r34 --pretrained --loss wbce --channels f3egr --aug d4 $T
$PY -m src.train --out runs/smoke_segformer   --model segformer_b2 --pretrained --loss wbce --lr 1e-4 $T
$PY -m src.train --out runs/smoke_deeplab     --model deeplab_r34 --pretrained --loss wbce $T
$PY -m src.train --out runs/smoke_gpdl        --model gpdl --loss mse $T
$PY -m src.train --out runs/smoke_heur        --model heuristic --channels 7,8 --loss wbce --iters 0
$PY -m src.train --out runs/smoke_lodo        --model unet --loss wbce --train_fams Vortex-small \
  --dev_fams nvdla-large --test_fams nvdla-large --select last --train_frac 0.5 $T
$PY -m src.evaluate runs/smoke_logreg runs/smoke_logregctx runs/smoke_unet runs/smoke_unet_dice runs/smoke_r34 \
  runs/smoke_segformer runs/smoke_deeplab runs/smoke_gpdl runs/smoke_heur --out results/smoke
$PY -m src.evaluate runs/smoke_unet runs/smoke_unet --ensemble smoke_ens --tta --out results/smoke
$PY -m src.train --out runs/smoke_adapt_replay --model unet --loss wbce --init runs/smoke_lodo/last.pt \
  --train_fams nvdla-large --train_n 2 --replay 0.5 --select last $T
$PY -m src.evaluate runs/smoke_unet --tta hflip --out results/smoke
$PY -m src.evaluate runs/smoke_lodo --dev_fams nvdla-large --test_fams nvdla-large --out results/smoke/lodo --label majority
$PY -m src.figures --runs smoke_logreg smoke_unet smoke_gpdl --dir results/smoke
echo "SMOKE TEST PASSED"
