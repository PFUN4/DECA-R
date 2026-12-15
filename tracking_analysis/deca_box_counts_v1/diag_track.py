import json, collections, numpy as np
from pathlib import Path
R = Path('/home/local/data/friday')
smp = json.load(open(R/'PCP-MV/data/nuscenes/v1.0-trainval/sample.json'))
by = collections.defaultdict(list)
for s in smp: by[s['scene_token']].append((s['timestamp'], s['token']))
IDX = {tok: (sc, i) for sc, l in by.items() for i, (_, tok) in enumerate(sorted(l))}
det = json.load(open(R/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'))['results']
mf = json.load(open(R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'))['results']
sc0 = IDX[next(iter(mf))][0]
toks = sorted([t for t in mf if IDX[t][0] == sc0], key=lambda t: IDX[t][1])
tr = collections.defaultdict(list)
for t in toks:
    D = np.array([d['translation'][:2] for d in det.get(t, []) if True]) if det.get(t) else np.zeros((0, 2))
    for r in mf[t]:
        dd = np.min(np.hypot(*(D - np.array(r['translation'][:2])).T)) if len(D) else 1e9
        tr[r['tracking_id']].append((IDX[t][1], round(r['tracking_score'], 5), round(float(dd), 3), r['tracking_name']))
lens = sorted(tr.items(), key=lambda kv: -len(kv[1]))
far = [(k, v) for k, v in lens if any(e[2] > 0.01 for e in v)]
print("tracks", len(lens), "with far boxes", len(far))
for k, v in far[:4]:
    j = next(i for i, e in enumerate(v) if e[2] > 0.01); print(k, v[max(0, j-3):j+6])
