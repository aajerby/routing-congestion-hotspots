"""Metrics.

Hotspot ranking metrics come from streaming logit histograms, so pooled PR-AUC and
ROC-AUC over hundreds of millions of tiles need only O(bins) memory. With 2^16 bins
on [-20, 20] (width 6e-4 in logit space), the only approximation is that scores
falling in the same bin count as ties.

NRMSE and SSIM replicate CircuitNet's utils/metrics.py: maps are clamped to [0, 1]
and quantised to uint8 first, and the test-set average skips samples whose score
is exactly 1 but still divides by N.
"""
import math

import cv2
import numpy as np
import torch
from skimage.metrics import normalized_root_mse


class RankHist:
    def __init__(self, bins=65536, lo=-20.0, hi=20.0, device='cuda'):
        self.bins, self.lo, self.hi = bins, lo, hi
        self.pos = torch.zeros(bins, dtype=torch.float64, device=device)
        self.neg = torch.zeros(bins, dtype=torch.float64, device=device)

    def update(self, logits, labels):
        x = logits.detach().float().flatten().clamp(self.lo, self.hi)
        idx = ((x - self.lo) * (self.bins / (self.hi - self.lo))).long().clamp_(0, self.bins - 1)
        lab = labels.flatten().to(idx.device).bool()
        self.pos += torch.bincount(idx[lab], minlength=self.bins).double()
        self.neg += torch.bincount(idx[~lab], minlength=self.bins).double()

    def merged(self, other):
        out = RankHist(self.bins, self.lo, self.hi, self.pos.device)
        out.pos, out.neg = self.pos + other.pos, self.neg + other.neg
        return out

    # Index k on the cumulative curves means: predict positive for the top k+1 bins.
    def _cum(self):
        return self.pos.flip(0).cumsum(0), self.neg.flip(0).cumsum(0)

    @property
    def n_pos(self):
        return float(self.pos.sum())

    @property
    def n_neg(self):
        return float(self.neg.sum())

    def prevalence(self):
        return self.n_pos / max(self.n_pos + self.n_neg, 1)

    def ap(self):
        if self.n_pos == 0:
            return float('nan')
        tp, fp = self._cum()
        recall = tp / self.n_pos
        precision = tp / (tp + fp).clamp(min=1)
        d_recall = torch.diff(recall, prepend=recall.new_zeros(1))
        return float((d_recall * precision).sum())

    def roc_auc(self):
        if self.n_pos == 0 or self.n_neg == 0:
            return float('nan')
        tp, fp = self._cum()
        z = tp.new_zeros(1)
        tpr = torch.cat([z, tp / self.n_pos])
        fpr = torch.cat([z, fp / self.n_neg])
        return float(torch.trapz(tpr, fpr))

    def threshold_logit(self, k):
        """Lower edge of the k-th highest bin: predict hotspot when logit >= this value."""
        return self.lo + (self.bins - 1 - k) * (self.hi - self.lo) / self.bins

    def index_at_fpr(self, target):
        _, fp = self._cum()
        ok = (fp / max(self.n_neg, 1) <= target).nonzero()
        return int(ok.max()) if len(ok) else 0

    def index_max_f1(self):
        tp, fp = self._cum()
        f1 = 2 * tp / (tp + fp + self.n_pos).clamp(min=1)
        return int(f1.argmax())

    def rates(self, k):
        tp, fp = self._cum()
        tp, fp = float(tp[k]), float(fp[k])
        fn, tn = self.n_pos - tp, self.n_neg - fp
        prec = tp / (tp + fp) if tp + fp else float('nan')
        rec = tp / self.n_pos if self.n_pos else float('nan')
        return {
            'threshold_logit': self.threshold_logit(k),
            'tpr': rec, 'fnr': fn / self.n_pos if self.n_pos else float('nan'),
            'fpr': fp / self.n_neg if self.n_neg else float('nan'),
            'precision': prec,
            'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float('nan'),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        }

    def curves(self, n=400):
        """Down-sampled PR and ROC curves for plotting."""
        tp, fp = self._cum()
        keep = torch.unique(torch.linspace(0, self.bins - 1, n, device=tp.device).long())
        tp, fp = tp[keep], fp[keep]
        return {
            'recall': (tp / max(self.n_pos, 1)).tolist(),
            'precision': (tp / (tp + fp).clamp(min=1)).tolist(),
            'fpr': (fp / max(self.n_neg, 1)).tolist(),
        }

    def summary(self):
        return {'pr_auc': self.ap(), 'roc_auc': self.roc_auc(), 'prevalence': self.prevalence(),
                'n_pos': self.n_pos, 'n_neg': self.n_neg}


# ---------------------------------------------------------------- CircuitNet continuous metrics
def _to_uint8(x):
    return (np.clip(np.asarray(x, dtype=np.float32), 0, 1) * 255.0).round().astype(np.uint8)


def nrms(target, pred):
    t, p = _to_uint8(target), _to_uint8(pred)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = normalized_root_mse(t.flatten(), p.flatten(), normalization='min-max')
    return 0.05 if math.isinf(v) or math.isnan(v) else float(v)


def _ssim(img1, img2):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean())


def ssim(target, pred):
    return _ssim(_to_uint8(target), _to_uint8(pred))


def official_mean(values):
    """CircuitNet test.py averaging: values equal to 1 are skipped but N stays the denominator."""
    values = list(values)
    return sum(v for v in values if v != 1) / max(len(values), 1)
