"""Train one model. The whole training split lives on the GPU in fp16, so there is no data loader.

Regression (CircuitNet FCN reproduction, --loss mse):
  python -m src.train --model gpdl --loss mse --iters 200000 --lr 2e-4 --out runs/gpdl_mse
Hotspot segmentation (--loss wbce | focal | dice):
  python -m src.train --model unet --loss wbce --iters 20000 --lr 1e-3 --out runs/unet_s0
  python -m src.train --model unet_r34 --pretrained --channels f11 --aug d4 --sampler family ...
Leave-one-design-out (no checkpoint selection on the held-out design):
  python -m src.train ... --train_fams RISCY ... --dev_fams zero-riscy --select last
Heuristics (no training; scored on dev once): --model heuristic --channels 1 --iters 0
Few-shot adaptation to a new design (fine-tune on its first N routed layouts):
  python -m src.train ... --init runs/best/best.pt --train_fams openc910-1 --train_n 4 --iters 1000 --lr 1e-4
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss

from src.data import channel_stats, load_split, parse_channels, rotation_perm, subset
from src.metrics import RankHist, nrms, official_mean, ssim
from src.models import MODELS, build_model, n_params


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--loss', required=True, choices=['mse', 'wbce', 'focal', 'dice'])
    p.add_argument('--label', default='any', choices=['any', 'majority'])
    p.add_argument('--channels', default='f3', help='feature set (f3, f7, f11, f3egr, egr) or indices like 1,2')
    p.add_argument('--iters', type=int, default=20000)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=0.0)
    p.add_argument('--base', type=int, default=32, help='U-Net width')
    p.add_argument('--depth', type=int, default=4, help='U-Net downsamplings')
    p.add_argument('--dropout', type=float, default=0.0, help='U-Net bottleneck dropout')
    p.add_argument('--pretrained', action='store_true', help='ImageNet encoder weights (smp models)')
    p.add_argument('--aug', default='hflip', choices=['none', 'hflip', 'd4'])
    p.add_argument('--sampler', default='uniform', choices=['uniform', 'family', 'sqrt'],
                   help='layout sampling: uniform, equal per design family, or proportional to sqrt(family size)')
    p.add_argument('--focal_alpha', type=float, default=0.25)
    p.add_argument('--focal_gamma', type=float, default=2.0)
    p.add_argument('--train_fams', nargs='+', help='override the official training families')
    p.add_argument('--dev_fams', nargs='+', help='override the dev family (nvdla-large)')
    p.add_argument('--test_fams', nargs='+', help='recorded for evaluation (leave-one-design-out)')
    p.add_argument('--train_frac', type=float, default=1.0, help='random fraction of training layouts per family')
    p.add_argument('--train_n', type=int, default=0,
                   help='keep only the first N training layouts of a seeded shuffle (nested across N); 0 = all')
    p.add_argument('--init', help='start from this checkpoint (weights, normalization, pos_weight): fine-tuning')
    p.add_argument('--replay', type=float, default=0.0,
                   help='fine-tuning: fraction of each batch drawn from the official training set, against forgetting')
    p.add_argument('--select', default='best', choices=['best', 'last'],
                   help='best: keep the best-dev-PR-AUC checkpoint; last: no selection')
    p.add_argument('--patience', type=int, default=0, help='stop after this many evals without dev improvement')
    p.add_argument('--eval_every', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--max_minutes', type=float, default=0, help='stop early after this wall time (0 = off)')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    args.channel_list = parse_channels(args.channels)
    if args.select == 'last':  # the dev curve is only logged, never used to stop or select
        args.patience = 0
    return args


def normalize(x, norm):
    """x: fp16 batch on GPU -> fp32, z-scored per channel when norm is given."""
    x = x.float()
    if norm is not None:
        mean = torch.tensor(norm['mean'], device=x.device).view(1, -1, 1, 1)
        std = torch.tensor(norm['std'], device=x.device).view(1, -1, 1, 1)
        x = (x - mean) / std
    return x


def rot90(x, k, perm):
    """Rotate (B,C,H,W) by k*90 degrees; odd k also swaps the horizontal/vertical channels (perm)."""
    x = torch.rot90(x, k, dims=(-2, -1))
    return x[:, perm] if k % 2 and perm is not None else x


def augment(x, targets, mode, perm):
    """Per-sample random flips (hflip) or any of the 8 dihedral transforms (d4). Targets are (B,1,H,W)."""
    if mode == 'none':
        return x, targets
    B = len(x)
    flip = (torch.rand(B, device=x.device) < 0.5).view(-1, 1, 1, 1)
    x = torch.where(flip, x.flip(-1), x)
    targets = [torch.where(flip, t.flip(-1), t) for t in targets]
    if mode == 'd4':
        k = torch.randint(0, 4, (B,), device=x.device)
        xs, ts = x.clone(), [t.clone() for t in targets]
        for r in range(1, 4):
            m = k == r
            if m.any():
                xs[m] = rot90(x[m], r, perm)
                for t_out, t in zip(ts, targets):
                    t_out[m] = torch.rot90(t[m], r, dims=(-2, -1))
        x, targets = xs, ts
    return x, targets


@torch.no_grad()
def predict(model, X, norm, bs=32, amp=True, channels=None, tta=False, perm=None):
    """Yields (start index, fp32 logits (B,H,W)) over X, which may live on CPU or GPU.

    channels selects input channels from X; tta='d4' averages logits over the 8 dihedral transforms,
    tta='hflip' over the identity and the horizontal flip (the training augmentation).
    """
    model.eval()
    tta = 'd4' if tta is True else tta
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        if channels is not None:
            x = x[:, channels]
        x = normalize(x.cuda(non_blocking=True), norm).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            if not tta:
                out = model(x).float()
            else:
                out = 0
                for flip in (False, True):
                    xf = x.flip(-1) if flip else x
                    for k in (range(4) if tta == 'd4' else [0]):
                        o = model(rot90(xf, k, perm).contiguous(memory_format=torch.channels_last)).float()
                        o = torch.rot90(o, -k, dims=(-2, -1))
                        out = out + (o.flip(-1) if flip else o)
                out = out / (8 if tta == 'd4' else 2)
        yield i, out.squeeze(1)


def evaluate_split(model, split, norm, regression, amp=True):
    hist = RankHist()
    nr, ss = [], []
    for i, logits in predict(model, split['X'], norm, amp=amp):
        hist.update(logits, split['y'][i:i + len(logits)])
        if regression:
            pred = torch.sigmoid(logits).cpu().numpy()
            tgt = split['y_cont'][i:i + len(logits)].float().cpu().numpy()
            for t, p in zip(tgt, pred):
                nr.append(nrms(t, p))
                ss.append(ssim(t, p))
    out = hist.summary()
    if regression:
        out.update(nrms=official_mean(nr), ssim=official_mean(ss))
    return out


def sampler_weights(families, mode):
    fams, counts = np.unique(families, return_counts=True)
    size = dict(zip(fams, counts))
    w = np.array([1.0 / size[f] if mode == 'family' else size[f] ** -0.5 for f in families])
    return torch.tensor(w / w.sum(), dtype=torch.float32, device='cuda')


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    regression = args.loss == 'mse'
    amp = not args.no_amp
    ch = args.channel_list
    perm = rotation_perm(ch)

    t0 = time.time()
    train = load_split('train', label=args.label, device='cuda', families=args.train_fams, channels=ch,
                       frac=args.train_frac, seed=args.seed)
    if args.train_n:
        keep = torch.randperm(len(train['X']), generator=torch.Generator().manual_seed(0))[:args.train_n]
        train = subset(train, keep.cuda()) | {'family': [train['family'][i] for i in keep],
                                               'names': [train['names'][i] for i in keep]}
    # Fine-tuning with replay: a fixed share of each batch comes from the official training layouts.
    src = load_split('train', label=args.label, device='cuda', channels=ch) if args.replay else None
    dev = load_split('dev', label=args.label, device='cuda', families=args.dev_fams, channels=ch)
    print(f'loaded train {len(train["X"])} / dev {len(dev["X"])} layouts, channels {ch} '
          f'in {time.time() - t0:.0f} s', flush=True)
    # A fixed random subset of training layouts, scored at every eval to track the generalization gap.
    g = torch.Generator().manual_seed(1234)
    track = subset(train, torch.randperm(len(train['X']), generator=g)[:256].cuda())

    # Regression keeps CircuitNet's [0,1] inputs; heuristics score raw maps; other models get train z-scoring.
    norm = None
    if not regression and args.model != 'heuristic':
        mean, std = channel_stats(train['X'])
        norm = {'mean': mean, 'std': std}
    n_pos = float(train['y'].sum(dtype=torch.float64))
    pos_weight = (train['y'].numel() - n_pos) / max(n_pos, 1)
    print(f'train hotspot prevalence {n_pos / train["y"].numel():.4f}, pos_weight {pos_weight:.2f}', flush=True)
    init = torch.load(args.init, map_location='cpu', weights_only=False) if args.init else None
    if init:  # fine-tuning keeps the source model's input scaling and class weighting
        norm, pos_weight = init['norm'], init['pos_weight']

    model = build_model(args.model, in_channels=len(ch), base=args.base, depth=args.depth,
                        dropout=args.dropout, pretrained=args.pretrained)
    if init:
        model.load_state_dict(init['model'])
    model = model.cuda().to(memory_format=torch.channels_last)
    print(f'{args.model}: {n_params(model):,} parameters', flush=True)
    if n_params(model) == 0:
        args.iters = 0
    pw = torch.tensor(pos_weight, device='cuda')

    def loss_fn(logits, y_cont, y):
        if regression:
            return F.mse_loss(torch.sigmoid(logits), y_cont)
        if args.loss == 'focal':
            return sigmoid_focal_loss(logits, y, alpha=args.focal_alpha, gamma=args.focal_gamma, reduction='mean')
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
        if args.loss == 'wbce':
            return bce
        p = torch.sigmoid(logits)  # soft Dice over the batch, added to the weighted BCE
        return bce + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)

    def save(state_extra, name):
        torch.save({'model': model.state_dict(), 'args': vars(args), 'norm': norm,
                    'pos_weight': pos_weight, **state_extra}, os.path.join(args.out, name))

    best, best_iter, history, bad = -1.0, 0, [], 0
    log = open(os.path.join(args.out, 'log.jsonl'), 'a')
    t_start, it = time.time(), 0

    def evaluate(it):
        m = evaluate_split(model, dev, norm, regression, amp)
        if not regression:
            m['train_pr_auc'] = evaluate_split(model, track, norm, False, amp)['pr_auc']
        m.update(iter=it, minutes=(time.time() - t_start) / 60)
        history.append(m)
        log.write(json.dumps(m) + '\n')
        log.flush()
        print('dev', {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, flush=True)
        return m

    if args.iters > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-7)
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        weights = sampler_weights(train['family'], args.sampler) if args.sampler != 'uniform' else None
        n_rep = round(args.bs * args.replay)
        n = len(train['X'])
        order, pos = torch.randperm(n, device='cuda'), 0
        run_loss = torch.zeros((), device='cuda')
        model.train()
        for it in range(1, args.iters + 1):
            if weights is not None:
                idx = torch.multinomial(weights, args.bs, replacement=True)
            else:
                if pos + args.bs > n:
                    order, pos = torch.randperm(n, device='cuda'), 0
                idx = order[pos:pos + args.bs]
                pos += args.bs
            if src is not None:
                idx = torch.randint(0, n, (args.bs - n_rep,), device='cuda')  # with replacement: k may be < bs
                r = torch.randint(0, len(src['X']), (n_rep,), device='cuda')
                x = normalize(torch.cat([train['X'][idx], src['X'][r]]), norm)
                targets = [torch.cat([train['y_cont'][idx], src['y_cont'][r]]).float().unsqueeze(1),
                           torch.cat([train['y'][idx], src['y'][r]]).float().unsqueeze(1)]
            else:
                x = normalize(train['X'][idx], norm)
                targets = [train['y_cont'][idx].float().unsqueeze(1), train['y'][idx].float().unsqueeze(1)]
            x, (target_cont, target_bin) = augment(x, targets, args.aug, perm)
            x = x.contiguous(memory_format=torch.channels_last)

            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), target_cont, target_bin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.detach()

            if it % 500 == 0:
                with open(os.path.join(args.out, 'heartbeat'), 'w') as f:  # liveness for other hosts
                    f.write(str(it))
                el = time.time() - t_start
                print(f'it {it} loss {run_loss.item() / 500:.5f} lr {sched.get_last_lr()[0]:.2e} '
                      f'{it / el:.1f} it/s eta {(args.iters - it) / (it / el) / 60:.1f} min', flush=True)
                run_loss.zero_()

            timeout = args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes
            if it % args.eval_every == 0 or it == args.iters or timeout:
                m = evaluate(it)
                # Hotspot models: keep the checkpoint with the best dev PR-AUC.
                if not regression and m['pr_auc'] > best:
                    best, best_iter, bad = m['pr_auc'], it, 0
                    if args.select == 'best':
                        save({'iter': it}, 'best.pt')
                else:
                    bad += 1
                model.train()
                if args.patience and not regression and bad >= args.patience:
                    print(f'stopping at iter {it}: no dev improvement for {bad} evals', flush=True)
                    break
            if timeout:
                print(f'stopping at iter {it}: --max_minutes reached', flush=True)
                break
        save({'iter': it}, 'last.pt')
    else:
        best = evaluate(0)['pr_auc']
        save({'iter': 0}, 'last.pt')

    summary = {'params': n_params(model), 'train_minutes': (time.time() - t_start) / 60,
               'iters_done': it, 'best_dev_pr_auc': best if not regression else -1.0, 'best_iter': best_iter,
               'final_dev': history[-1], 'train_names': train['names'] if args.train_n else None}
    with open(os.path.join(args.out, 'train_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('done', summary, flush=True)


if __name__ == '__main__':
    main()
