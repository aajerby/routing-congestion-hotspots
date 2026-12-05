"""Dataset statistics per family: layout counts, native grid sizes, hotspot prevalence under both label rules.

  python -m src.eda            -> prints a table, writes results/eda.json
"""
import json
import os

import numpy as np

from src.data import FAMILIES, load_family, official_families, official_stems


def main():
    official, covered = official_stems(), official_families()
    rows = {}
    for split, fams in FAMILIES.items():
        for fam in fams:
            meta, a = load_family(fam)
            names = meta['names']
            keep = [i for i, s in enumerate(names) if fam not in covered or s in official]
            any_pos, maj_pos, drc_pos, empty = [], [], [], 0
            for i in keep:
                f = np.asarray(a['ovf_frac'][i], dtype=np.float32)
                any_pos.append((f > 0).mean())
                maj_pos.append((f >= 0.5).mean())
                empty += int((f > 0).sum() == 0)
                if 'drc_frac' in a:
                    drc_pos.append((np.asarray(a['drc_frac'][i], dtype=np.float32) > 0).mean())
            shapes = np.array([meta['stats'][i]['shape'] for i in keep])
            ovf_max = np.array([meta['stats'][i]['ovf_max'] for i in keep])
            ovf_min = np.array([meta['stats'][i]['ovf_min'] for i in keep])
            rows[fam] = {
                'split': split, 'packed': len(names), 'used': len(keep), 'skipped_missing_maps': len(meta['skipped']),
                'native_h': [int(shapes[:, 0].min()), int(np.median(shapes[:, 0])), int(shapes[:, 0].max())],
                'native_w': [int(shapes[:, 1].min()), int(np.median(shapes[:, 1])), int(shapes[:, 1].max())],
                'prev_any': float(np.mean(any_pos)), 'prev_majority': float(np.mean(maj_pos)),
                'prev_drc': float(np.mean(drc_pos)) if drc_pos else None,
                'layouts_without_hotspots': empty,
                'ovf_min': float(ovf_min.min()), 'ovf_max_median': float(np.median(ovf_max)),
            }
    for split in ('train', 'test'):
        print(f"{split}: {sum(r['used'] for r in rows.values() if r['split'] == split)} layouts used")
    hdr = f"{'family':14s}{'split':6s}{'used':>6s}{'native HxW (median)':>22s}{'prev any':>10s}{'prev maj':>10s}{'no-hot':>8s}{'ovf min':>9s}"
    print(hdr)
    for fam, r in rows.items():
        print(f"{fam:14s}{r['split']:6s}{r['used']:6d}{r['native_h'][1]:>14d}x{r['native_w'][1]:<7d}"
              f"{r['prev_any']:10.4f}{r['prev_majority']:10.4f}{r['layouts_without_hotspots']:8d}{r['ovf_min']:9.2f}")
    os.makedirs('results', exist_ok=True)
    with open('results/eda.json', 'w') as f:
        json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
