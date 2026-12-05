"""Tables and figures for the report, from results/*.json and runs/*/log.jsonl.

  python -m src.report        -> results/tables.md, results/runs_summary.json, results/fig_*.pdf

Missing runs are skipped, so this works on partial results too.
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R = 'results'
TEST_FAMS = ['zero-riscy', 'openc910-1', 'Vortex-large']
PAPER = {'nrms': (0.036, 0.001), 'ssim': (0.872, 0.005)}   # CircuitNet 2.0, GPDL/FCN on N14
plt.rcParams.update({'font.size': 8, 'figure.dpi': 200, 'axes.spines.top': False, 'axes.spines.right': False})


def load(name, d=R):
    p = os.path.join(d, f'{name}.json')
    return json.load(open(p)) if os.path.exists(p) else None


def summary(run):
    p = os.path.join('runs', run, 'train_summary.json')
    return json.load(open(p)) if os.path.exists(p) else None


def dev_score(run):
    s = summary(run)
    return s['best_dev_pr_auc'] if s else float('nan')


def ms(vals, fmt='{:.3f}'):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return '-'
    if len(vals) == 1:
        return fmt.format(vals[0])
    return f'{fmt.format(np.mean(vals))} ± {fmt.format(np.std(vals, ddof=1))}'


def seeds(prefix, n=3):
    rs = [load(f'{prefix}_s{s}') for s in range(n)]
    return [r for r in rs if r]


def table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main_rows():
    """Main comparison on the official test designs: (label, list of result dicts)."""
    spec = [
        ('RUDY (no learning)', ['p2h_rudy']), ('RUDY-pin (no learning)', ['p2h_rudy_pin']),
        ('eGR overflow (no learning)', ['p2h_egr_overflow']), ('eGR utilization (no learning)', ['p2h_egr_util']),
        ('LogReg, f3', ['logreg_s0', 'logreg_s1', 'logreg_s2']),
        ('LogReg + context, f3', ['logreg_ctx_s0', 'logreg_ctx_s1', 'logreg_ctx_s2']),
        ('LogReg, f7', ['p2f_logreg_f7']), ('LogReg + context, f7', ['p2f_logregctx_f7']),
        ('LogReg, f11', ['p2f_logreg_f11']), ('LogReg + context, f11', ['p2f_logregctx_f11']),
        ('GPDL/FCN, MSE (CircuitNet recipe)', ['gpdl_mse', 'gpdl_mse_s1', 'gpdl_mse_s2']),
        ('GPDL, hotspot loss', ['gpdl_hotspot', 'gpdl_hotspot_s1', 'gpdl_hotspot_s2']),
        ('U-Net, Phase 1 recipe, f3', ['unet_s0', 'unet_s1', 'unet_s2']),
        ('Best model, f3', ['p2final_f3_s0', 'p2final_f3_s1', 'p2final_f3_s2']),
        ('Best model, f7 (placement only)', ['p2final_f7_s0', 'p2final_f7_s1', 'p2final_f7_s2']),
        ('Best model, best inputs', ['p2final_best_s0', 'p2final_best_s1', 'p2final_best_s2']),
        ('  + 3-seed ensemble', ['ens_best']), ('  + ensemble and h-flip TTA', ['ens_best_ttaflip']),
        ('  + ensemble and D4 TTA', ['ens_best_tta']),
    ]
    rows = []
    for label, names in spec:
        rs = [r for r in (load(n) for n in names) if r]
        if rs:
            rows.append((label, rs))
    return rows


def fmt_main(rows):
    out = []
    for label, rs in rows:
        ci = rs[0]['ci']['pooled'] if len(rs) == 1 else None
        pooled = ms([r['test']['pooled']['pr_auc'] for r in rs])
        if ci:
            pooled += f" [{ci['lo']:.3f}, {ci['hi']:.3f}]"
        out.append([label, f"{rs[0]['params']:,}", ms([r['dev']['pr_auc'] for r in rs]), pooled,
                    ms([r['macro']['pr_auc'] for r in rs])] +
                   [ms([r['test'][f]['pr_auc'] for r in rs]) for f in TEST_FAMS] +
                   [ms([r['test']['pooled']['roc_auc'] for r in rs]),
                    ms([r['test']['pooled']['at_dev_fpr']['fpr'] for r in rs]),
                    ms([r['test']['pooled']['at_dev_fpr']['fnr'] for r in rs]),
                    f"{rs[0]['latency']['gpu_ms']:.2f}"])
    return table(out, ['Model', 'Params', 'Dev PR-AUC', 'Test PR-AUC (pooled) [95% CI]', 'Macro PR-AUC'] +
                 TEST_FAMS + ['ROC-AUC', 'FPR @dev thr', 'FNR @dev thr', 'GPU ms/layout'])


def ablation(names_labels, title):
    """One row per variant; mean +- std over the seed runs <name>, <name>_s1, <name>_s2 that exist
    (or over an explicit list of run names)."""
    rows = []
    for name, label in names_labels:
        names = name if isinstance(name, list) else [name, f'{name}_s1', f'{name}_s2']
        ss = [s for s in (summary(n) for n in names) if s]
        rs = [r for r in (load(n) for n in names) if r]
        if not ss:
            continue
        rows.append([label, f"{rs[0]['params']:,}" if rs else '-', len(ss),
                     ms([s['best_dev_pr_auc'] for s in ss], '{:.4f}'), ms([s.get('best_iter') for s in ss], '{:.0f}'),
                     ms([r['macro']['pr_auc'] for r in rs]), ms([r['test']['pooled']['pr_auc'] for r in rs]),
                     f"{rs[0]['latency']['gpu_ms']:.2f}" if rs else '-'])
    return f'### {title}\n\n' + table(rows, ['Variant', 'Params', 'Seeds', 'Dev PR-AUC (selection)', 'Best iter',
                                              'Test macro PR-AUC', 'Test pooled PR-AUC', 'GPU ms'])


RECIPE = [('p2r_base', 'baseline (h-flip, uniform)'), ('p2r_d4', '+ D4 augmentation'),
          ('p2r_fam', '+ family-balanced sampling'), ('p2r_sqrt', '+ sqrt-balanced sampling'),
          ('p2r_d4_fam', 'D4 + family'), ('p2r_d4_sqrt', 'D4 + sqrt'), ('p2r_d4_fam_wd', 'D4 + family + wd 0.05'),
          ('p2r_d4_fam_drop', 'D4 + family + dropout 0.3'), ('p2r_d4_fam_dice', 'D4 + family, BCE + Dice'),
          ('p2r_d4_fam_focal', 'D4 + family, focal loss'), ('p2r_wd', 'baseline + wd 0.05'),
          ('p2r_drop', 'baseline + dropout 0.3'), ('p2r_dice', 'baseline, BCE + Dice'),
          ('p2r_focal', 'baseline, focal loss'), ('p2r_lr1e-3', 'baseline, lr 1e-3')]
ARCH = [('p2a_unet_d2', 'U-Net depth 2'), ('p2a_unet_d3', 'U-Net depth 3'), ('p2r_base', 'U-Net depth 4 (ref.)'),
        ('p2a_unet_d5', 'U-Net depth 5'), ('p2a_unet_b16', 'U-Net width 16'), ('p2a_unet_b64', 'U-Net width 64'),
        ('p2a_gpdl', 'GPDL (CircuitNet FCN)'), ('p2a_unet_r34', 'U-Net ResNet-34, scratch'),
        ('p2a_unet_r34_pre', 'U-Net ResNet-34, ImageNet'), ('p2a_deeplab_r34_pre', 'DeepLabV3+ ResNet-34, ImageNet'),
        ('p2a_segformer_b2', 'SegFormer-B2, scratch'), ('p2a_segformer_b2_pre', 'SegFormer-B2, ImageNet'),
        ('p2a_segformer_b2_pre_lr1e-4', 'SegFormer-B2, ImageNet, lr 1e-4')]
FEATS = [(['p2final_f3_s0', 'p2final_f3_s1', 'p2final_f3_s2'], 'f3: macro, RUDY, RUDY-pin (CircuitNet)'), ('p2f_no_macro', 'f3 without macro'),
         ('p2f_no_rudy', 'f3 without RUDY'), ('p2f_no_rudypin', 'f3 without RUDY-pin'),
         ('p2f_f7', 'f7: all placement maps'), ('p2f_egr', 'eGR maps only'), ('p2f_f3egr', 'f3 + eGR'),
         ('p2f_f11', 'f11: all maps')]
REG = [(['p2final_best_s0', 'p2final_best_s1', 'p2final_best_s2'], 'best model (no extra regularization)'),
       ('p3r_drop', '+ dropout 0.3'), ('p3r_wd', '+ wd 0.05'), ('p3r_lr1e-4', 'lr 1e-4'),
       ('p3r_d4', '+ D4 augmentation'), ('p3r_sqrt', '+ sqrt-balanced sampling'), ('p3r_dice', 'BCE + Dice')]
SCALING = [('p2d_riscy', 'RISCY only'), ('p2d_riscy_fpu', 'RISCY + RISCY-FPU'),
           ('p2d_riscy_fpu_nvs', '+ nvdla-small'), ('p2d_small_only', 'nvdla-small + Vortex-small only'),
           ('p2d_frac0.02', '2% of layouts, all 4 designs'), ('p2d_frac0.1', '10% of layouts'),
           ('p2d_frac0.3', '30% of layouts'), (['p2final_best_s0', 'p2final_best_s1', 'p2final_best_s2'], '100% (all 4 designs)')]


def lodo_table():
    fams = ['RISCY', 'RISCY-FPU', 'nvdla-small', 'Vortex-small', 'nvdla-large', 'zero-riscy', 'openc910-1', 'Vortex-large']
    rows, data = [], {}
    for h in fams:
        row = [h]
        for kind in ('best', 'f3', 'logreg'):
            r = load(f'p2l_{kind}_{h}', os.path.join(R, 'lodo'))
            v = r['test'][h]['pr_auc'] if r else float('nan')
            data.setdefault(kind, []).append(v)
            row.append(f'{v:.3f}' if r else '-')
        r = load(f'p2l_best_{h}', os.path.join(R, 'lodo'))
        row.append(f"{r['test'][h]['prevalence']:.3f}" if r else '-')
        rows.append(row)
    return table(rows, ['Held-out design', 'Best model', 'Best model, f3', 'LogReg', 'Prevalence']), fams, data


def repro_table():
    rs = [r for r in (load(n) for n in ('gpdl_mse', 'gpdl_mse_s1', 'gpdl_mse_s2')) if r]
    if not rs:
        return ''
    rows = [['CircuitNet 2.0 paper', f"{PAPER['nrms'][0]:.3f} ± {PAPER['nrms'][1]:.3f}",
             f"{PAPER['ssim'][0]:.3f} ± {PAPER['ssim'][1]:.3f}", '-'],
            [f'Ours ({len(rs)} seeds)', ms([r['test']['pooled']['nrms'] for r in rs], '{:.4f}'),
             ms([r['test']['pooled']['ssim'] for r in rs], '{:.4f}'),
             ms([r['test']['pooled']['roc_auc'] for r in rs])]]
    rows += [[f'  {f}', ms([r['test'][f]['nrms'] for r in rs], '{:.4f}'), ms([r['test'][f]['ssim'] for r in rs], '{:.4f}'),
              ms([r['test'][f]['roc_auc'] for r in rs])] for f in TEST_FAMS]
    return table(rows, ['', 'NRMS', 'SSIM', 'Hotspot ROC-AUC'])


def analysis_table(names):
    rows = []
    for name, label in names:
        r = load(name)
        if not r:
            continue
        for f in TEST_FAMS:
            t = r['test'][f]
            g = t['regions']
            rows.append([label, f, f"{t['at_dev_fpr']['fpr']:.3f}", f"{t['at_own_fpr']['tpr']:.3f}",
                         f"{t['at_dev_fpr']['tpr']:.3f}",
                         ' / '.join(f"{g[k]['pr_auc']:.3f}" for k in ('macro', 'near_macro', 'open')),
                         ' / '.join(f"{g[k]['prevalence']:.3f}" for k in ('macro', 'near_macro', 'open')),
                         f"{t['layout_ap_median']:.3f}", f"{t['rank_spearman_hotspot_frac']:.3f}",
                         f"{t['rank_spearman_ovf_sum']:.3f}", f"{t['drc']['roc_auc']:.3f}"])
    return table(rows, ['Model', 'Design', 'Test FPR at dev thr (target 0.05)', 'TPR at own 5% FPR', 'TPR at dev thr',
                        'PR-AUC macro / near / open', 'Prevalence macro / near / open', 'Median layout AP',
                        'Spearman (hotspot frac)', 'Spearman (total overflow)', 'DRC ROC-AUC'])


def adapt_table():
    """Plain fine-tuning (p2t) and fine-tuning with replay of the training set (p3t), on the same layouts."""
    rows = []
    for h in TEST_FAMS:
        d, dr = os.path.join(R, 'adapt', h), os.path.join(R, 'adapt_replay', h)
        row = [h]
        for name, dd in [('p2final_best_s0', d)] + [(f'p2t_{h}_k{k}', d) for k in (1, 4, 16)] + \
                        [(f'p3t_{h}_k{k}', dr) for k in (1, 4, 16)]:
            r = load(name, dd)
            row.append(f"{r['test'][h]['pr_auc']:.3f}" if r else '-')
        r = load('p2final_best_s0', d)
        row.append(str(round(r['test'][h]['n_pos'] + r['test'][h]['n_neg']) // 65536) if r else '-')
        rows.append(row)
    return table(rows, ['Test design', 'Zero-shot', 'k = 1', 'k = 4', 'k = 16',
                        'k = 1, replay', 'k = 4, replay', 'k = 16, replay', 'Eval layouts'])


def majority_table():
    rows = []
    for name, label in [('logreg_s0', 'LogReg f3'), ('logreg_ctx_s0', 'LogReg + context f3'), ('unet_s0', 'U-Net Phase 1'),
                        ('p2final_f3_s0', 'Best f3'), ('p2final_best_s0', 'Best')]:
        a, m = load(name), load(name, os.path.join(R, 'majority'))
        if a and m:
            rows.append([label, f"{a['macro']['pr_auc']:.3f}", f"{m['macro']['pr_auc']:.3f}",
                         f"{m['test']['pooled']['prevalence']:.4f}"])
    return table(rows, ['Model (trained on "any")', 'Macro PR-AUC, "any" label', 'Macro PR-AUC, "majority" label',
                        'Majority prevalence'])


# ---------------------------------------------------------------- figures
def fig_curves():
    pairs = [('p2r_base', 'U-Net $b$=32, f3, seed 0'), (None, 'U-Net $b$=64, f3, seed 0')]
    try:
        pairs[1] = (os.path.basename(os.path.realpath('runs/p2final_f3_s0')), pairs[1][1])
    except OSError:
        pass
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, (run, title) in zip(axes, pairs):
        p = os.path.join('runs', run or '', 'log.jsonl')
        if not run or not os.path.exists(p):
            continue
        log = [json.loads(l) for l in open(p)]
        it = [m['iter'] for m in log]
        ax.plot(it, [m.get('train_pr_auc', np.nan) for m in log], label='train designs (256 layouts)')
        ax.plot(it, [m['pr_auc'] for m in log], label='dev design (nvdla-large)')
        ax.set(title=title, xlabel='iteration')
    axes[0].set_ylabel('AP (PR-AUC)')
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'fig_curves.pdf'))


def fig_bars(items, fname, ylabel='Test macro PR-AUC', dev=True):
    def seeds_of(n):
        return n if isinstance(n, list) else [n, f'{n}_s1', f'{n}_s2']

    items = [(n, l) for n, l in items if load(seeds_of(n)[0])]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(3.3, 0.22 * len(items) + 0.8))
    y = np.arange(len(items))

    def bar(vals):
        vals = [v for v in vals if v is not None and not np.isnan(v)]
        return np.mean(vals), (np.std(vals, ddof=1) if len(vals) > 1 else 0)

    test = [bar([load(m)['macro']['pr_auc'] for m in seeds_of(n) if load(m)]) for n, _ in items]
    ax.barh(y + 0.2, [t[0] for t in test], 0.4, xerr=[t[1] for t in test], label='test (macro)')
    if dev:
        dv = [bar([dev_score(m) for m in seeds_of(n)]) for n, _ in items]
        ax.barh(y - 0.2, [t[0] for t in dv], 0.4, xerr=[t[1] for t in dv], label='dev (selection)')
    ax.set_yticks(y, [l for _, l in items], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel('PR-AUC')
    # Above the axes: inside, it covers the top bars.
    ax.legend(fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, fname), bbox_inches='tight')


def fig_lodo(fams, data):
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    x = np.arange(len(fams))
    for j, (kind, label) in enumerate([('best', 'best model'), ('f3', 'best model, f3'), ('logreg', 'LogReg')]):
        ax.bar(x + (j - 1) * 0.27, data.get(kind, [np.nan] * len(fams)), 0.27, label=label)
    ax.set_xticks(x, fams, fontsize=7)
    ax.set_ylabel('PR-AUC on held-out design')
    ax.legend(fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'fig_lodo.pdf'), bbox_inches='tight')


def fig_pr(rows):
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.2), sharey=True)
    for ax, f in zip(axes, ['pooled'] + TEST_FAMS):
        for label, rs in rows:
            if 'no learning' in label or 'ensemble' in label or 'Phase 1' in label or ', f7' in label:
                continue
            c = rs[0]['test'][f]['curves']
            ax.plot(c['recall'], c['precision'], lw=1, label=label)
        ax.axhline(rows[0][1][0]['test'][f]['prevalence'], ls=':', c='gray', lw=0.8)
        ax.set(title=f, xlabel='Recall', xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel('Precision')
    axes[-1].legend(fontsize=5, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'fig_pr_all.pdf'))


def fig_errors(runs):
    """Error maps at the dev threshold: TP white, FP red, FN blue, for one layout per test design."""
    inp = os.path.join(R, 'figure_inputs.npz')
    runs = [(n, l) for n, l in runs if load(n) and os.path.exists(os.path.join(R, f'{n}_samples.npz'))]
    if not os.path.exists(inp) or not runs:
        return
    inputs = np.load(inp)
    names = list(inputs.keys())
    cols = ['RUDY', 'Hotspots (GT)'] + [l for _, l in runs]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(1.25 * len(cols), 1.3 * len(names)))
    axes = np.atleast_2d(axes)
    for i, n in enumerate(names):
        x = inputs[n].astype(np.float32)
        gt = x[3] > 0.5
        axes[i, 0].imshow(x[1], cmap='gray')
        axes[i, 1].imshow(gt, cmap='gray')
        for j, (run, _) in enumerate(runs):
            r = load(run)
            thr = 1 / (1 + np.exp(-r['dev']['at_fpr']['threshold_logit']))
            pred = np.load(os.path.join(R, f'{run}_samples.npz'))[n].astype(np.float32) >= thr
            img = np.zeros(gt.shape + (3,))
            img[gt & pred] = 1
            img[~gt & pred] = (0.9, 0.2, 0.2)
            img[gt & ~pred] = (0.2, 0.4, 1.0)
            axes[i, j + 2].imshow(img)
        axes[i, 0].set_ylabel(n.split('_')[0], fontsize=10)
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=10)
    for a in axes.flat:
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(R, 'fig_errors.pdf'))


def collect_runs():
    out = {}
    for d in sorted(glob.glob('runs/*/')):
        name = os.path.basename(os.path.normpath(d))
        if name.startswith(('smoke_', 'bench_')) or os.path.islink(d.rstrip('/')):
            continue
        s, a = summary(name), os.path.join(d, 'args.json')
        logp = os.path.join(d, 'log.jsonl')
        out[name] = {'args': json.load(open(a)) if os.path.exists(a) else None, 'summary': s,
                     'log': [json.loads(l) for l in open(logp)] if os.path.exists(logp) else []}
    with open(os.path.join(R, 'runs_summary.json'), 'w') as f:
        json.dump(out, f)


def main():
    collect_runs()
    rows = main_rows()
    lodo, fams, data = lodo_table()
    md = ['# Results tables (generated by src/report.py)', '',
          '## Main comparison: official CircuitNet-N14 test designs', '', fmt_main(rows), '',
          'Pooled = all test tiles (97% zero-riscy). Macro = mean over the three test designs. '
          'Thresholds are set on dev at 5% FPR. Mean ± std over seeds where there are several.', '',
          '## Ablations (chosen on dev; test shown for reference)', '',
          ablation(RECIPE, 'Training recipe (U-Net, f3)'), '', ablation(ARCH, 'Architecture (f3, best recipe)'), '',
          ablation(FEATS, 'Input features (best architecture and recipe)'), '',
          ablation(REG, 'Regularization on the best model (f11 inputs)'), '',
          ablation(SCALING, 'Training data: designs vs. layouts'), '',
          '## Leave-one-design-out (train on the other 7 designs, fixed budget, no selection)', '', lodo, '',
          '## Few-shot adaptation: fine-tune on k routed layouts of the new design (PR-AUC on its other layouts)', '',
          adapt_table(), '',
          '## CircuitNet GPDL/FCN reproduction', '', repro_table(), '',
          '## Error analysis', '', analysis_table([('logreg_ctx_s0', 'LogReg + context f3'),
                                                   ('p2final_f3_s0', 'Best f3'), ('p2final_best_s0', 'Best')]), '',
          '## Label robustness', '', majority_table(), '']
    with open(os.path.join(R, 'tables.md'), 'w') as f:
        f.write('\n'.join(md))
    fig_curves()
    fig_bars(RECIPE, 'fig_recipe.pdf')
    fig_bars(ARCH, 'fig_arch.pdf')
    fig_bars(FEATS, 'fig_features.pdf')
    fig_bars(SCALING, 'fig_scaling.pdf')
    fig_bars(REG, 'fig_reg.pdf')
    fig_lodo(fams, data)
    if rows:
        fig_pr(rows)
    fig_errors([('logreg_ctx_s0', 'LogReg + ctx, f3'), ('p2final_f3_s0', 'U-Net b64, f3'), ('p2final_best_s0', 'U-Net b64, f11')])
    print(open(os.path.join(R, 'tables.md')).read())


if __name__ == '__main__':
    main()
