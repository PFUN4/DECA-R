import json, collections, numpy as np
from pathlib import Path
R = Path('/home/local/data/friday')
det = json.load(open(R/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'))['results']
mf = json.load(open(R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'))['results']
tot = collections.Counter(); miss = collections.Counter(); dist = []
for t, rows in list(mf.items())[:600]:
    D = collections.defaultdict(list)
    for d in det.get(t, []): D[d['detection_name']].append(d['translation'][:2])
    D = {c: np.array(v) for c, v in D.items()}
    for r in rows:
        c = r['tracking_name']; tot[c] += 1
        m = np.min(np.hypot(*(D[c] - np.array(r['translation'][:2])).T)) if c in D else 1e9
        if m > 0.01: miss[c] += 1
        dist.append(m)
print({c: '%d/%d' % (miss[c], tot[c]) for c in tot})
d = np.array(dist); print('dist quantiles', np.quantile(d[d < 1e8], [0.1, 0.3, 0.5, 0.6, 0.7, 0.9]))
