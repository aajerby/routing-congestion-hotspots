"""Print the tuning run with the best dev PR-AUC as 'run_dir loss lr': python scripts/select_config.py runs/tune_*"""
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
    with open(os.path.join(run, 'args.json')) as f:
        a = json.load(f)
    print(f'{run}: best dev PR-AUC {score:.4f}', file=sys.stderr)
    if best is None or score > best[0]:
        best = (score, run, a['loss'], a['lr'])
if best is None:
    sys.exit('no finished tuning runs')
print(best[1], best[2], best[3])
