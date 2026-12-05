"""Check the histogram-based PR/ROC metrics against scikit-learn: python -m tests.test_metrics"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.metrics import RankHist


def main():
    rng = np.random.default_rng(0)
    for prevalence in (0.02, 0.2):
        y = rng.random(2_000_000) < prevalence
        logits = rng.normal(size=y.shape) + 1.5 * y
        h = RankHist(device='cpu')
        for chunk in np.array_split(np.arange(len(y)), 7):  # streaming updates
            h.update(torch.from_numpy(logits[chunk]), torch.from_numpy(y[chunk]))
        ap, auc = average_precision_score(y, logits), roc_auc_score(y, logits)
        print(f'prev {prevalence}: AP {h.ap():.5f} vs sklearn {ap:.5f}; ROC-AUC {h.roc_auc():.5f} vs {auc:.5f}')
        assert abs(h.ap() - ap) < 1e-3 and abs(h.roc_auc() - auc) < 1e-3
        k = h.index_at_fpr(0.05)
        r = h.rates(k)
        thr = h.threshold_logit(k)
        fpr = ((logits >= thr) & ~y).sum() / (~y).sum()
        assert r['fpr'] <= 0.05 and abs(r['fpr'] - fpr) < 1e-5, (r['fpr'], fpr)
    print('metrics OK')


if __name__ == '__main__':
    main()
