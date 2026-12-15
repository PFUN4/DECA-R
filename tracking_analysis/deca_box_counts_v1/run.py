"""Box counts cited in the paper that had no committed source (claims ledger, 15 Dec 2026).
(a) Kalman tracker, PCP-MV val: own predicted boxes of KF_PRED (boxes not in KF, matched by sample, id and position), split
    into those after the track's last detection-backed frame (terminal) and those inside gaps that later close.
(b) 3DMOTFormer, CenterPoint val: output boxes that coincide with no CenterPoint detection of the same class in the same
    sample (centre within 1 cm), i.e. boxes the tracker wrote itself."""
import json, collections, sys
import numpy as np
from pathlib import Path
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent
smp = json.load(open(R/'PCP-MV/data/nuscenes/v1.0-trainval/sample.json'))
by = collections.defaultdict(list)
for s in smp: by[s['scene_token']].append((s['timestamp'], s['token']))
IDX = {tok: (sc, i) for sc, l in by.items() for i, (_, tok) in enumerate(sorted(l))}
res = {}
# (a)
kf = json.load(open(R/'deca_second_tracker_v1/KF/tracking_result.json'))['results']
kp = json.load(open(R/'deca_second_tracker_v1/KF_PRED/tracking_result.json'))['results']
key = lambda tok, r: (tok, r['tracking_id'], round(r['translation'][0], 3), round(r['translation'][1], 3))
real = {key(t, r) for t, rows in kf.items() for r in rows}
last = collections.defaultdict(lambda: -1)
for t, rows in kf.items():
    sc, i = IDX[t]
    for r in rows: last[(sc, r['tracking_id'])] = max(last[(sc, r['tracking_id'])], i)
own = term = 0
for t, rows in kp.items():
    sc, i = IDX[t]
    for r in rows:
        if key(t, r) in real: continue
        own += 1; term += i > last[(sc, r['tracking_id'])]
res['kalman_pcpmv'] = dict(kf_boxes=sum(map(len, kf.values())), kf_pred_boxes=sum(map(len, kp.values())), own_predicted=own,
                           terminal=term, interior=own - term, ids_in_kf_pred_not_in_kf=None)
print('(a)', res['kalman_pcpmv'], flush=True); del kf, kp, real
# (b)
det = json.load(open(R/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'))['results']
mf = json.load(open(R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'))['results']
n = own = 0
for t, rows in mf.items():
    D = collections.defaultdict(list)
    for d in det.get(t, []): D[d['detection_name']].append(d['translation'][:2])
    D = {c: np.array(v) for c, v in D.items()}
    for r in rows:
        n += 1; c = D.get(r['tracking_name'])
        if c is None or np.min(np.hypot(*(c - np.array(r['translation'][:2])).T)) > 0.01: own += 1
res['3dmotformer_cp'] = dict(boxes=n, not_a_detection=own, share=own/n)
print('(b)', res['3dmotformer_cp'], flush=True)
json.dump(res, open(OUT/'summary.json', 'w'), indent=1); print('DONE')
