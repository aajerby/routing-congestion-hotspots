"""Resize CircuitNet-N14 routability maps to 256x256 and pack them per design family.

Features and the continuous label follow CircuitNet's generate_training_set.py
(cubic zoom, then per-map min-max). The official label is min-max scaled per
layout, so it cannot be thresholded consistently. The hotspot label therefore
comes from the raw GR overflow: we store, for every 256x256 tile, the fraction
of native gcells whose horizontal+vertical overflow is positive.

Channels (the first three are CircuitNet's congestion inputs):
   0 macro_region   1 RUDY          2 RUDY_pin
   3 cell_density   4 RUDY_long     5 RUDY_short    6 RUDY_pin_long
   7 eGR_h_overflow 8 eGR_v_overflow 9 eGR_h_util  10 eGR_v_util   (early global routing)

Output per family in OUT/<family>/:
  X.npy         (N, 11, 256, 256) float16  the channels above
  y_cont.npy    (N, 256, 256)     float16  official continuous congestion label
  ovf_frac.npy  (N, 256, 256)     float16  fraction of overflowing gcells per tile
  drc_frac.npy  (N, 256, 256)     float16  fraction of gcells with a DRC violation (zeros if the map is missing)
  meta.json     names, native shapes, raw overflow and DRC statistics

Usage: python data/preprocess.py --raw ~/data/raw_full --out ~/data/full [--families ...]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
from scipy import ndimage

EGR = 'congestion/congestion_early_global_routing'
FEATURES = [
    'macro_region', 'RUDY/RUDY', 'RUDY/RUDY_pin',
    'cell_density', 'RUDY/RUDY_long', 'RUDY/RUDY_short', 'RUDY/RUDY_pin_long',
    f'{EGR}/overflow_based/congestion_eGR_horizontal_overflow',
    f'{EGR}/overflow_based/congestion_eGR_vertical_overflow',
    f'{EGR}/utilization_based/congestion_eGR_horizontal_util',
    f'{EGR}/utilization_based/congestion_eGR_vertical_util',
]
LABELS = [
    'congestion/congestion_global_routing/overflow_based/congestion_GR_horizontal_overflow',
    'congestion/congestion_global_routing/overflow_based/congestion_GR_vertical_overflow',
]
DRC = 'DRC/DRC_all'
SIZE = 256


def load(path):
    obj = np.load(path)
    if isinstance(obj, np.lib.npyio.NpzFile):
        with obj:
            obj = obj[obj.files[0]]
    return np.squeeze(np.asarray(obj, dtype=np.float32))


def resize(a):
    # Same as CircuitNet's resize(): cubic spline zoom to 256x256.
    return ndimage.zoom(a, (SIZE / a.shape[0], SIZE / a.shape[1]), order=3)


def std(a):
    # Same as CircuitNet's std(): per-map min-max, all-zero maps left unchanged.
    if a.max() == 0:
        return a
    return (a - a.min()) / (a.max() - a.min())


def area_frac(mask):
    return cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def process(job):
    root, stem = job
    feats = [std(resize(load(os.path.join(root, d, stem + '.npz')))) for d in FEATURES]
    h, v = (load(os.path.join(root, d, stem + '.npz')) for d in LABELS)
    cont = std(resize(h) + resize(v))
    ovf = h + v
    drc_path = os.path.join(root, DRC, stem + '.npz')
    drc = load(drc_path) if os.path.exists(drc_path) else None
    stats = {
        'shape': list(ovf.shape),
        'ovf_min': float(ovf.min()),
        'ovf_max': float(ovf.max()),
        'ovf_sum': float(np.clip(ovf, 0, None).sum()),
        'native_pos_frac': float((ovf > 0).mean()),
        'drc': drc is not None,
        'drc_sum': float(drc.sum()) if drc is not None else None,
    }
    drc_frac = area_frac(drc > 0) if drc is not None else np.zeros((SIZE, SIZE), np.float32)
    return np.stack(feats), cont, area_frac(ovf > 0), drc_frac, stats


def stems_for(root):
    sets = []
    for d in FEATURES + LABELS:
        files = os.listdir(os.path.join(root, d))
        sets.append({os.path.splitext(f)[0] for f in files if f.endswith('.npz')})
    common = set.intersection(*sets)
    missing = set.union(*sets) - common
    return sorted(common), sorted(missing)


def pack_family(raw, out, family, workers):
    root = os.path.join(raw, family)
    stems, missing = stems_for(root)
    if missing:
        print(f'{family}: {len(missing)} samples lack one of the maps; skipped')
    dst = os.path.join(out, family)
    os.makedirs(dst, exist_ok=True)
    n = len(stems)
    open_mm = np.lib.format.open_memmap
    X = open_mm(os.path.join(dst, 'X.npy'), mode='w+', dtype=np.float16, shape=(n, len(FEATURES), SIZE, SIZE))
    yc = open_mm(os.path.join(dst, 'y_cont.npy'), mode='w+', dtype=np.float16, shape=(n, SIZE, SIZE))
    fr = open_mm(os.path.join(dst, 'ovf_frac.npy'), mode='w+', dtype=np.float16, shape=(n, SIZE, SIZE))
    dr = open_mm(os.path.join(dst, 'drc_frac.npy'), mode='w+', dtype=np.float16, shape=(n, SIZE, SIZE))

    t0 = time.time()
    stats = []
    with Pool(workers) as pool:
        for i, (x, c, f, d, s) in enumerate(pool.imap(process, [(root, s) for s in stems], chunksize=8)):
            X[i], yc[i], fr[i], dr[i] = x, c, f, d
            stats.append(s)
            if (i + 1) % 500 == 0:
                print(f'  {family}: {i + 1}/{n} ({time.time() - t0:.0f} s)', flush=True)
    for a in (X, yc, fr, dr):
        a.flush()
    with open(os.path.join(dst, 'meta.json'), 'w') as fh:
        json.dump({'family': family, 'features': FEATURES, 'names': stems, 'skipped': missing,
                   'stats': stats}, fh)
    print(f'{family}: {n} samples in {time.time() - t0:.0f} s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', default=os.path.expanduser('~/data/raw_full'))
    p.add_argument('--out', default=os.path.expanduser('~/data/full'))
    p.add_argument('--families', nargs='*')
    p.add_argument('--workers', type=int, default=os.cpu_count())
    args = p.parse_args()
    families = args.families or sorted(d for d in os.listdir(args.raw) if not d.startswith('.'))
    for fam in families:
        if os.path.exists(os.path.join(args.out, fam, 'meta.json')):
            print(f'{fam}: already packed')
            continue
        pack_family(args.raw, args.out, fam, args.workers)


if __name__ == '__main__':
    main()
