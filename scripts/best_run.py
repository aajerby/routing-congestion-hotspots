"""Print the run directory with the best dev PR-AUC: python scripts/best_run.py runs/p2r_* [runs/x ...]"""
import json
import os
import sys

best = None
for run in sys.argv[1:]:
    path = os.path.join(run, 'train_summary.json')
    if not os.path.exists(path):
        continue
    with open(path) as f:
        score = json.load(f)['best_dev_pr_auc']
    print(f'{run}: best dev PR-AUC {score:.4f}', file=sys.stderr)
    if best is None or score > best[0]:
        best = (score, run)
if best is None:
    sys.exit('no finished runs')
print(best[1])
