"""Load packed CircuitNet-N14 families (see data/preprocess.py) as tensors.

Splits are design-disjoint. Train and test are CircuitNet's official N14 lists.
nvdla-large is not used by either list, so it serves as the dev set. Any other
family list (leave-one-design-out, data scaling) can be passed explicitly; layouts
of families covered by the official lists are always filtered to those lists.
"""
import csv
import json
import os

import numpy as np
import torch

DATA_ROOT = os.environ.get('CN_DATA', os.path.expanduser('~/data/full'))
SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'splits')

FAMILIES = {
    'train': ['RISCY', 'RISCY-FPU', 'nvdla-small', 'Vortex-small'],
    'dev': ['nvdla-large'],
    'test': ['zero-riscy', 'openc910-1', 'Vortex-large'],
}
ALL_FAMILIES = FAMILIES['train'] + FAMILIES['dev'] + FAMILIES['test']
# Smoke tests override the families, e.g. CN_SPLITS='{"train":["Vortex-small"],...}'; this skips the official lists.
OVERRIDE = 'CN_SPLITS' in os.environ
if OVERRIDE:
    FAMILIES = json.loads(os.environ['CN_SPLITS'])

CHANNELS = ['macro_region', 'RUDY', 'RUDY_pin', 'cell_density', 'RUDY_long', 'RUDY_short', 'RUDY_pin_long',
            'eGR_h_overflow', 'eGR_v_overflow', 'eGR_h_util', 'eGR_v_util']
FEATURE_SETS = {
    'f3': [0, 1, 2],                         # CircuitNet's congestion inputs
    'f7': [0, 1, 2, 3, 4, 5, 6],             # every placement-stage map
    'f11': list(range(11)),                  # + early global routing
    'f3egr': [0, 1, 2, 7, 8, 9, 10],
    'egr': [7, 8, 9, 10],
}
# Channels that trade places under a 90-degree rotation (horizontal <-> vertical).
HV_PAIRS = [(7, 8), (9, 10)]

# A 256x256 tile is a hotspot if any / at least half of its native gcells overflow.
LABEL_RULES = {'any': lambda frac: frac > 0, 'majority': lambda frac: frac >= 0.5}


def parse_channels(spec):
    """'f3' | 'f11' | ... or a comma list of channel indices such as '1,2'."""
    if spec in FEATURE_SETS:
        return FEATURE_SETS[spec]
    return [int(c) for c in spec.split(',')]


def rotation_perm(channels):
    """Position permutation of the selected channels that applies the H/V swap of a 90-degree rotation."""
    pos = {c: i for i, c in enumerate(channels)}
    perm = list(range(len(channels)))
    for a, b in HV_PAIRS:
        if a in pos and b in pos:
            perm[pos[a]], perm[pos[b]] = pos[b], pos[a]
    return perm


_official = None


def official_stems():
    global _official
    if _official is None:
        _official = set()
        for split in ('train', 'test'):
            with open(os.path.join(SPLIT_DIR, f'{split}_N14.csv')) as f:
                _official |= {os.path.splitext(os.path.basename(row[0]))[0] for row in csv.reader(f) if row}
    return _official


def official_families():
    return set(FAMILIES['train'] + FAMILIES['test']) if not OVERRIDE else set()


def load_family(family, root=DATA_ROOT):
    d = os.path.join(root, family)
    with open(os.path.join(d, 'meta.json')) as f:
        meta = json.load(f)
    arrays = {k: np.load(os.path.join(d, f'{k}.npy'), mmap_mode='r')
              for k in ('X', 'y_cont', 'ovf_frac', 'drc_frac') if os.path.exists(os.path.join(d, f'{k}.npy'))}
    return meta, arrays


def load_split(split=None, label='any', device='cpu', root=DATA_ROOT, families=None, channels=None,
               frac=1.0, seed=0, drc=False, chunk=256):
    """Returns X (N,C,H,W) fp16, y_cont (N,H,W) fp16, y (N,H,W) uint8 [, y_drc], family, names and stats.

    Tensors are allocated once on `device` and filled in chunks, so host memory stays small.
    frac < 1 keeps a random fraction of every family's layouts (data-scaling runs).
    """
    families = families or FAMILIES[split]
    official = official_families()
    rng = np.random.default_rng(seed)
    plan = []
    for family in families:
        meta, a = load_family(family, root)
        idx = [i for i, s in enumerate(meta['names']) if family not in official or s in official_stems()]
        if frac < 1:
            idx = sorted(rng.choice(idx, max(1, round(frac * len(idx))), replace=False).tolist())
        plan.append((family, meta, a, idx))
    n = sum(len(p[3]) for p in plan)
    ch = channels if channels is not None else list(range(plan[0][2]['X'].shape[1]))
    H, W = plan[0][2]['X'].shape[2:]
    out = {
        'X': torch.empty((n, len(ch), H, W), dtype=torch.float16, device=device),
        'y_cont': torch.empty((n, H, W), dtype=torch.float16, device=device),
        'y': torch.empty((n, H, W), dtype=torch.uint8, device=device),
        'family': [], 'names': [], 'stats': [], 'channels': ch,
    }
    if drc:
        out['y_drc'] = torch.empty((n, H, W), dtype=torch.uint8, device=device)
    pos = 0
    for family, meta, a, idx in plan:
        for s in range(0, len(idx), chunk):
            sel = idx[s:s + chunk]
            m = len(sel)
            # np.ix_ reads only the selected channel planes from the memmap (3x faster than all 11 for f3).
            out['X'][pos:pos + m] = torch.from_numpy(np.ascontiguousarray(a['X'][np.ix_(sel, ch)]))
            out['y_cont'][pos:pos + m] = torch.from_numpy(np.ascontiguousarray(a['y_cont'][sel]))
            out['y'][pos:pos + m] = torch.from_numpy(LABEL_RULES[label](a['ovf_frac'][sel]).astype(np.uint8))
            if drc:
                d = a['drc_frac'][sel] if 'drc_frac' in a else np.zeros((m, H, W), np.float16)
                out['y_drc'][pos:pos + m] = torch.from_numpy((d > 0).astype(np.uint8))
            pos += m
        out['family'] += [family] * len(idx)
        out['names'] += [meta['names'][i] for i in idx]
        out['stats'] += [meta['stats'][i] for i in idx]
    return out


def subset(split, idx):
    """Rows idx (list or tensor) of a loaded split, for the tracked training subset."""
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in split.items()
            if torch.is_tensor(v) or k == 'channels'}


def channel_stats(X, chunk=256):
    """Per-channel mean and std of an (N,C,H,W) tensor, computed in chunks."""
    s = torch.zeros(X.shape[1], dtype=torch.float64, device=X.device)
    ss = torch.zeros_like(s)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].double()
        s += x.sum(dim=(0, 2, 3))
        ss += (x * x).sum(dim=(0, 2, 3))
    n = X.shape[0] * X.shape[2] * X.shape[3]
    mean = s / n
    std = (ss / n - mean ** 2).clamp(min=0).sqrt()
    # A channel that is constant in training (e.g. macro_region on a macro-free design) keeps unit scale;
    # dividing by a ~0 std would blow up its values on designs where it varies.
    std = torch.where(std < 1e-4, torch.ones_like(std), std)
    return mean.float().tolist(), std.float().tolist()
