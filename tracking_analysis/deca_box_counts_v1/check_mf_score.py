"""Independent check of (b): 3DMOTFormer writes inactive tracks with tracking_score = 0.1 x the score of the track's last
active box (trainer.py, score_factor). Count boxes whose score is 0.1x the score of the same track's latest earlier box
that was not itself such a box."""
import json, collections
from pathlib import Path
R = Path('/home/local/data/friday')
smp = json.load(open(R/'PCP-MV/data/nuscenes/v1.0-trainval/sample.json'))
by = collections.defaultdict(list)
for s in smp: by[s['scene_token']].append((s['timestamp'], s['token']))
IDX = {tok: (sc, i) for sc, l in by.items() for i, (_, tok) in enumerate(sorted(l))}
mf = json.load(open(R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'))['results']
tr = collections.defaultdict(list)
for t, rows in mf.items():
    sc, i = IDX[t]
    for r in rows: tr[(sc, r['tracking_id'])].append((i, r['tracking_score']))
n = inact = 0
for k, seq in tr.items():
    seq.sort(); last_active = None
    for i, s in seq:
        n += 1
        if last_active is not None and abs(s - 0.1*last_active) <= 1e-6*max(1, last_active): inact += 1
        else: last_active = s
print(dict(boxes=n, inactive_by_score=inact, share=inact/n))
