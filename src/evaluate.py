"""Evaluate trained runs: thresholds are chosen on dev, then applied once to the held-out test families.

  python -m src.evaluate runs/logreg_s0 runs/unet_s0 ... --label any --fpr 0.05
  python -m src.evaluate runs/a runs/b runs/c --ensemble unet_ens [--tta [d4|hflip]]  (one model: mean of logits)
  python -m src.evaluate runs/lodo_x --test_fams zero-riscy --out results/lodo

Writes results/<name>.json (metrics with bootstrap CIs, curves, regions, DRC transfer, ranking, latency),
results/<name>_layouts.npz (per-layout records) and results/<name>_samples.npz (figure layouts).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

from src.data import FAMILIES, load_split, rotation_perm
from src.metrics import RankHist, nrms, official_mean, ssim
from src.models import build_from_args, n_params
from src.train import predict

COARSE_BINS = 2048   # per-layout histograms for the bootstrap
N_BOOT = 1000
NEAR_PX = 8          # "near a macro": within this many tiles of a macro edge


def load_run(run):
    ckpt = 'best.pt' if os.path.exists(os.path.join(run, 'best.pt')) else 'last.pt'
    state = torch.load(os.path.join(run, ckpt), map_location='cpu', weights_only=False)
    a = state['args']
    a.setdefault('channel_list', [0, 1, 2])
    model = build_from_args(a)
    model.load_state_dict(state['model'])
    return model.cuda().eval().to(memory_format=torch.channels_last), state, ckpt


class Unit:
    """One evaluated predictor: a run, or an ensemble of runs whose logits are averaged."""

    def __init__(self, runs, tta=False):
        self.runs = runs
        self.members = [load_run(r) for r in runs]
        self.tta = tta
        a = self.members[0][1]['args']
        self.args, self.ckpt, self.iter = a, self.members[0][2], self.members[0][1].get('iter')
        self.regression = a['loss'] == 'mse'

    def logits(self, X, bs=32):
        gens = [predict(m, X, s['norm'], bs=bs, channels=s['args']['channel_list'], tta=self.tta,
                        perm=rotation_perm(s['args']['channel_list'])) for m, s, _ in self.members]
        for outs in zip(*gens):
            yield outs[0][0], sum(o for _, o in outs) / len(outs)

    def params(self):
        return sum(n_params(m) for m, _, _ in self.members)


def figure_indices(split, fams):
    """One fixed layout per test family: the one with median hotspot fraction among layouts that have hotspots."""
    frac = split['y'].float().mean(dim=(1, 2)).numpy()
    fam = np.array(split['family'])
    picks = {}
    for f in fams:
        idx = np.where((fam == f) & (frac > 0))[0]
        if len(idx):
            picks[f] = int(idx[np.argsort(frac[idx])[len(idx) // 2]])
    return picks


@torch.no_grad()
def latency(model, in_channels):
    x = torch.rand(1, in_channels, 256, 256)
    out = {}
    xg = x.cuda().contiguous(memory_format=torch.channels_last)
    for _ in range(10):
        model(xg)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(100):
        model(xg)
    torch.cuda.synchronize()
    out['gpu_ms'] = (time.perf_counter() - t) / 100 * 1e3
    cpu = model.cpu().to(memory_format=torch.contiguous_format)
    torch.set_num_threads(os.cpu_count())
    for _ in range(2):
        cpu(x)
    t = time.perf_counter()
    for _ in range(10):
        cpu(x)
    out['cpu_ms'] = (time.perf_counter() - t) / 10 * 1e3
    model.cuda().to(memory_format=torch.channels_last)
    return out


def layout_ap(logits, labels):
    """Exact average precision of every layout in a batch: (B,H,W) logits and labels -> (B,)."""
    lg = logits.flatten(1)
    lab = labels.flatten(1).float()
    order = lg.argsort(dim=1, descending=True)
    lab = lab.gather(1, order)
    tp = lab.cumsum(1)
    prec = tp / torch.arange(1, lab.shape[1] + 1, device=lab.device)
    npos = lab.sum(1)
    return torch.where(npos > 0, (prec * lab).sum(1) / npos.clamp(min=1), torch.full_like(npos, float('nan')))


def coarse_hist(logits, labels, bins=COARSE_BINS, lo=-20.0, hi=20.0):
    """Per-layout positive/negative counts over logit bins: (B,H,W) -> two (B,bins) tensors."""
    B = len(logits)
    idx = ((logits.flatten(1).clamp(lo, hi) - lo) * (bins / (hi - lo))).long().clamp_(0, bins - 1)
    idx = idx + torch.arange(B, device=idx.device).view(-1, 1) * bins
    lab = labels.flatten(1).to(idx.device).bool()
    pos = torch.bincount(idx[lab], minlength=B * bins).view(B, bins).float()
    neg = torch.bincount(idx[~lab], minlength=B * bins).view(B, bins).float()
    return pos, neg


def ap_batched(pos, neg):
    """Average precision of each row of (R,bins) histograms, same estimator as RankHist.ap."""
    tp, fp = pos.flip(1).cumsum(1), neg.flip(1).cumsum(1)
    npos = tp[:, -1:].clamp(min=1)
    recall = tp / npos
    precision = tp / (tp + fp).clamp(min=1)
    d = torch.diff(recall, dim=1, prepend=torch.zeros_like(recall[:, :1]))
    return (d * precision).sum(1)


def bootstrap(pos, neg, fam, fams, n_boot=N_BOOT, seed=0):
    """Layouts resampled with replacement within each family. Returns per-family, pooled and macro PR-AUC CIs."""
    g = torch.Generator(device='cuda').manual_seed(seed)
    fam = np.asarray(fam)
    per_f, pooled_pos, pooled_neg = {}, 0, 0
    for f in fams:
        rows = torch.as_tensor(np.where(fam == f)[0], device='cuda')
        n = len(rows)
        draw = torch.randint(0, n, (n_boot, n), generator=g, device='cuda')
        W = torch.zeros(n_boot, n, device='cuda').scatter_add_(1, draw, torch.ones_like(draw, dtype=torch.float))
        P, N = W @ pos[rows], W @ neg[rows]
        per_f[f] = ap_batched(P, N)
        pooled_pos, pooled_neg = pooled_pos + P, pooled_neg + N

    def ci(v):
        v = v.cpu().numpy()
        return {'lo': float(np.percentile(v, 2.5)), 'hi': float(np.percentile(v, 97.5)), 'std': float(v.std())}

    out = {f: ci(v) for f, v in per_f.items()}
    out['pooled'] = ci(ap_batched(pooled_pos, pooled_neg))
    out['macro'] = ci(torch.stack(list(per_f.values())).mean(0))
    return out


def regions(x_macro):
    """(B,H,W) masks: inside a macro, within NEAR_PX of one, elsewhere."""
    inside = x_macro > 0.5
    k = 2 * NEAR_PX + 1
    near = F.max_pool2d(inside.float().unsqueeze(1), k, stride=1, padding=NEAR_PX).squeeze(1).bool() & ~inside
    return {'macro': inside, 'near_macro': near, 'open': ~inside & ~near}


def run_eval(name, unit, dev, test, fpr_target, out_dir, label):
    regression = unit.regression
    dev_hist = RankHist()
    for i, logits in unit.logits(dev['X']):
        dev_hist.update(logits, dev['y'][i:i + len(logits)])
    k_fpr = dev_hist.index_at_fpr(fpr_target)
    k_f1 = dev_hist.index_max_f1()
    thr = dev_hist.threshold_logit(k_fpr)

    fams = list(dict.fromkeys(test['family']))
    fam = np.array(test['family'])
    hists = {f: RankHist() for f in fams}
    reg_h = {f: {r: RankHist() for r in ('macro', 'near_macro', 'open')} for f in fams}
    drc_h = {f: RankHist() for f in fams}
    nr = {f: [] for f in fams}
    ss = {f: [] for f in fams}
    N = len(test['X'])
    lay = {k: np.zeros(N, np.float32) for k in ('ap', 'pos_frac', 'prob_mean', 'pred_frac', 'nrms', 'ssim')}
    cpos = torch.zeros(N, COARSE_BINS, device='cuda')
    cneg = torch.zeros_like(cpos)
    picks = figure_indices(test, fams)
    samples = {}
    for i, logits in unit.logits(test['X']):
        B = len(logits)
        y = test['y'][i:i + B].cuda()
        p = torch.sigmoid(logits)
        lay['ap'][i:i + B] = layout_ap(logits, y).cpu().numpy()
        lay['pos_frac'][i:i + B] = y.float().mean((1, 2)).cpu().numpy()
        lay['prob_mean'][i:i + B] = p.mean((1, 2)).cpu().numpy()
        lay['pred_frac'][i:i + B] = (logits >= thr).float().mean((1, 2)).cpu().numpy()
        cpos[i:i + B], cneg[i:i + B] = coarse_hist(logits, y)
        masks = regions(test['X'][i:i + B, 0].cuda().float())
        y_drc = test['y_drc'][i:i + B].cuda()
        for j in range(B):
            f = fam[i + j]
            hists[f].update(logits[j], y[j])
            drc_h[f].update(logits[j], y_drc[j])
            for r, m in masks.items():
                reg_h[f][r].update(logits[j][m[j]], y[j][m[j]])
            if regression:
                t = test['y_cont'][i + j].float().numpy()
                pj = p[j].cpu().numpy()
                lay['nrms'][i + j], lay['ssim'][i + j] = nrms(t, pj), ssim(t, pj)
                nr[f].append(float(lay['nrms'][i + j]))
                ss[f].append(float(lay['ssim'][i + j]))
            if i + j in picks.values():
                samples[test['names'][i + j]] = p[j].cpu().numpy().astype(np.float16)

    pooled = None
    for h in hists.values():
        pooled = h if pooled is None else pooled.merged(h)
    ovf_sum = np.array([s.get('ovf_sum', np.nan) for s in test['stats']], np.float32)

    def report(h, f=None):
        r = h.summary()
        r['at_dev_fpr'] = h.rates(k_fpr)
        r['at_dev_max_f1'] = h.rates(k_f1)
        r['at_own_fpr'] = h.rates(h.index_at_fpr(fpr_target))   # oracle: threshold set on this family
        r['curves'] = h.curves()
        if regression:
            vals_n = sum(nr.values(), []) if f is None else nr[f]
            vals_s = sum(ss.values(), []) if f is None else ss[f]
            r['nrms'], r['ssim'] = official_mean(vals_n), official_mean(vals_s)
            r['nrms_plain'], r['ssim_plain'] = float(np.mean(vals_n)), float(np.mean(vals_s))
        if f is not None:
            sel = fam == f
            ok = ~np.isnan(lay['ap'][sel])
            r['layout_ap_median'] = float(np.median(lay['ap'][sel][ok])) if ok.any() else float('nan')
            # Can the model rank placements of one design by routability? (layout-level, within family)
            r['rank_spearman_hotspot_frac'] = float(spearmanr(lay['prob_mean'][sel], lay['pos_frac'][sel])[0])
            r['rank_kendall_hotspot_frac'] = float(kendalltau(lay['prob_mean'][sel], lay['pos_frac'][sel])[0])
            r['rank_spearman_ovf_sum'] = float(spearmanr(lay['prob_mean'][sel], ovf_sum[sel])[0])
            r['regions'] = {k: {**v.summary(), 'at_dev_fpr': v.rates(k_fpr)} for k, v in reg_h[f].items()}
            r['drc'] = drc_h[f].summary()
        return r

    per_fam = {f: report(h, f) for f, h in hists.items()}
    macro = {k: float(np.mean([per_fam[f][k] for f in fams])) for k in ('pr_auc', 'roc_auc')}
    macro.update({f'{k}_at_dev_fpr': float(np.mean([per_fam[f]['at_dev_fpr'][k] for f in fams]))
                  for k in ('fpr', 'fnr', 'precision', 'f1')})
    m0, s0, _ = unit.members[0]
    result = {
        'run': name, 'members': [os.path.basename(os.path.normpath(r)) for r in unit.runs], 'tta': unit.tta,
        'checkpoint': unit.ckpt, 'iter': unit.iter, 'args': unit.args, 'params': unit.params(), 'label': label,
        'dev': {**dev_hist.summary(), 'fpr_target': fpr_target,
                'at_fpr': dev_hist.rates(k_fpr), 'at_max_f1': dev_hist.rates(k_f1)},
        'test': {'pooled': report(pooled), **per_fam},
        'macro': macro,
        'ci': bootstrap(cpos, cneg, fam, fams),
        'latency': latency(m0, len(s0['args']['channel_list'])),
    }
    with open(os.path.join(out_dir, f'{name}.json'), 'w') as fh:
        json.dump(result, fh, indent=1)
    np.savez_compressed(os.path.join(out_dir, f'{name}_layouts.npz'), names=np.array(test['names']),
                        family=fam, ovf_sum=ovf_sum, **lay)
    np.savez_compressed(os.path.join(out_dir, f'{name}_samples.npz'), **samples)
    t, c = result['test']['pooled'], result['ci']
    print(f"{name}: test PR-AUC {t['pr_auc']:.4f} [{c['pooled']['lo']:.3f}, {c['pooled']['hi']:.3f}] "
          f"macro {macro['pr_auc']:.4f} ROC-AUC {t['roc_auc']:.4f} "
          f"FPR {t['at_dev_fpr']['fpr']:.3f} FNR {t['at_dev_fpr']['fnr']:.3f}"
          + (f" NRMS {t['nrms']:.4f} SSIM {t['ssim']:.4f}" if regression else ''), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--label', default='any', choices=['any', 'majority'])
    p.add_argument('--fpr', type=float, default=0.05)
    p.add_argument('--out', default='results')
    p.add_argument('--dev_fams', nargs='+')
    p.add_argument('--test_fams', nargs='+')
    p.add_argument('--ensemble', help='evaluate all runs as one ensemble with this name')
    p.add_argument('--tta', nargs='?', const='d4', choices=['d4', 'hflip'],
                   help='average over the 8 dihedral transforms (d4, the default) or over h-flips only')
    p.add_argument('--exclude_from', help="drop the layouts a run was fine-tuned on (its train_summary's train_names)")
    p.add_argument('--skip_done', action='store_true', help='skip runs already evaluated with this version')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = load_split('dev', label=args.label, families=args.dev_fams)
    test = load_split('test', label=args.label, families=args.test_fams, drc=True)
    if args.exclude_from:
        seen = set(json.load(open(os.path.join(args.exclude_from, 'train_summary.json')))['train_names'])
        keep = [i for i, n in enumerate(test['names']) if n not in seen]
        test = {k: (v[keep] if torch.is_tensor(v) else [v[i] for i in keep] if isinstance(v, list) and k != 'channels'
                    else v) for k, v in test.items()}
        print(f'evaluating on {len(keep)} layouts not used for fine-tuning', flush=True)
    # Ground truth for the figure layouts, shared by all runs.
    picks = figure_indices(test, list(dict.fromkeys(test['family'])))
    np.savez_compressed(os.path.join(args.out, 'figure_inputs.npz'), **{
        test['names'][i]: np.concatenate([test['X'][i, :3].float().numpy(),
                                          test['y'][i:i + 1].float().numpy(),
                                          test['y_cont'][i:i + 1].float().numpy()]).astype(np.float16)
        for i in picks.values()})
    suffix = {None: '', 'd4': '_tta', 'hflip': '_ttaflip'}[args.tta]
    units = [(args.ensemble + suffix, args.runs)] if args.ensemble else \
        [(os.path.basename(os.path.normpath(r)) + suffix, [r]) for r in args.runs]
    for name, runs in units:
        path = os.path.join(args.out, f'{name}.json')
        if args.skip_done and os.path.exists(path) and 'ci' in json.load(open(path)):
            print(f'{name}: done, skipped')
            continue
        unit = Unit(runs, tta=args.tta)
        run_eval(name, unit, dev, test, args.fpr, args.out, args.label)


if __name__ == '__main__':
    main()
