"""Report figures from results/*.json: python -m src.figures --runs logreg_s0 logreg_ctx_s0 unet_s0

  results/fig_pr.pdf           pooled test PR curves
  results/fig_families.pdf     test PR-AUC per family
  results/fig_qualitative.pdf  inputs, ground truth and predictions for one layout per test family
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.data import FAMILIES

LABELS = {'logreg': 'LogReg (per tile)', 'logreg_ctx': 'LogReg + context', 'unet': 'U-Net', 'gpdl': 'GPDL'}


def label_of(r):
    a = r['args']
    base = LABELS.get(a['model'], a['model'])
    return base + (' (MSE)' if a['loss'] == 'mse' else '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--dir', default='results')
    args = p.parse_args()
    res = [json.load(open(os.path.join(args.dir, f'{r}.json'))) for r in args.runs]

    plt.rcParams.update({'font.size': 8, 'figure.dpi': 200})
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for r in res:
        c = r['test']['pooled']['curves']
        ax.plot(c['recall'], c['precision'], label=f"{label_of(r)} ({r['test']['pooled']['pr_auc']:.3f})")
    ax.axhline(res[0]['test']['pooled']['prevalence'], ls=':', c='gray', lw=0.8, label='prevalence')
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, 'fig_pr.pdf'))

    fams = FAMILIES['test']
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    w = 0.8 / len(res)
    for j, r in enumerate(res):
        ax.bar(np.arange(len(fams)) + j * w, [r['test'][f]['pr_auc'] for f in fams], w, label=label_of(r))
    ax.set_xticks(np.arange(len(fams)) + 0.4 - w / 2, fams)
    ax.set_ylabel('Test PR-AUC')
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, 'fig_families.pdf'))

    inputs = np.load(os.path.join(args.dir, 'figure_inputs.npz'))
    preds = [np.load(os.path.join(args.dir, f'{r}_samples.npz')) for r in args.runs]
    names = list(inputs.keys())
    cols = ['Macro', 'RUDY', 'RUDY pin', 'Hotspots (GT)'] + [label_of(r) for r in res]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(1.1 * len(cols), 1.15 * len(names)))
    axes = np.atleast_2d(axes)
    for i, n in enumerate(names):
        x = inputs[n].astype(np.float32)
        imgs = [x[0], x[1], x[2], x[3]] + [pr[n].astype(np.float32) for pr in preds]
        for j, im in enumerate(imgs):
            a = axes[i, j]
            # MSE runs predict the small continuous label, not a probability: scale to their own max
            mse = j >= 4 and res[j - 4]['args']['loss'] == 'mse'
            a.imshow(im, cmap='gray' if j < 3 else 'magma', vmin=0,
                     vmax=None if j < 3 or mse else 1)
            a.set_xticks([]), a.set_yticks([])
            if i == 0:
                a.set_title(cols[j], fontsize=6)
        axes[i, 0].set_ylabel(n.split('_')[0], fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, 'fig_qualitative.pdf'))
    print('figures written to', args.dir)


if __name__ == '__main__':
    main()
