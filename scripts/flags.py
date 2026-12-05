"""Print a run's training options as command-line flags, to reuse its configuration in a later stage.

  python scripts/flags.py runs/p2r_d4_fam aug sampler wd dropout loss   -> --aug d4 --sampler family ...
  python scripts/flags.py runs/gpdl_hotspot all                          -> every option except out/seed
"""
import json
import os
import sys

SKIP = {'out', 'seed', 'channel_list'}
run, keys = sys.argv[1], sys.argv[2:]
with open(os.path.join(run, 'args.json')) as f:
    a = json.load(f)
if keys == ['all']:
    keys = [k for k in a if k not in SKIP]
flags = []
for k in keys:
    v = a.get(k)
    if v is None or v is False:
        continue
    if v is True:
        flags.append(f'--{k}')
    elif isinstance(v, list):
        flags += [f'--{k}'] + [str(x) for x in v]
    else:
        flags += [f'--{k}', str(v)]
print(' '.join(flags))
