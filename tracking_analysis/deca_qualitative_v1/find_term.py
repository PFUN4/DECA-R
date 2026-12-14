"""Find a val pedestrian whose Kalman track (deca_second_tracker_v1 KF_PRED) ends while the person is still annotated,
and whose own predicted boxes after the last detection drift more than 2 m from that person (false positives, and the
person is missed). Owner = the ground-truth pedestrian closest to the track over its detected frames."""
import json, numpy as np, pickle
from pathlib import Path
from collections import defaultdict
R = Path('/home/local/data/friday'); V = R/'PCP-MV/data/nuscenes/v1.0-trainval'
frames = json.load(open(R/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
order, scene, si = {}, {}, -1
for i, f in enumerate(frames):
    si += f['first']; order[f['token']] = i; scene[f['token']] = si
cat = {c['token']: c['name'] for c in json.load(open(V/'category.json'))}
inst = {i['token']: cat[i['category_token']] for i in json.load(open(V/'instance.json'))}
G = defaultdict(dict)                                  # instance -> frame -> annotation (with sensor points)
for a in json.load(open(V/'sample_annotation.json')):
    if a['sample_token'] in order and inst[a['instance_token']].startswith('human.pedestrian') and a['num_lidar_pts'] > 0:
        G[a['instance_token']][order[a['sample_token']]] = np.array(a['translation'][:2])
byf = defaultdict(list)
for k, v in G.items():
    for t in v: byf[t].append(k)
ego = {x['token']: np.array(x['ego2global_translation'][:2]) for x in pickle.load(open(R/'PCP-MV/data/nuscenes/nuscenes_infos_val.pkl', 'rb'))['infos']}
T = defaultdict(dict)
for tok, rows in json.load(open(R/'deca_second_tracker_v1/KF_PRED/tracking_result.json'))['results'].items():
    for r in rows:
        if r['tracking_name'] == 'pedestrian': T[(scene[tok], r['tracking_id'])][order[tok]] = r
KF = defaultdict(set)
for tok, rows in json.load(open(R/'deca_second_tracker_v1/KF/tracking_result.json'))['results'].items():
    for r in rows:
        if r['tracking_name'] == 'pedestrian': KF[(scene[tok], r['tracking_id'])].add(order[tok])
C = []
for k, tr in T.items():
    det = sorted(KF.get(k, ()))
    if len(det) < 8: continue
    last = det[-1]; term = [t for t in tr if t > last]
    if len(term) < 4: continue
    cand = [g for g in byf[last] if np.hypot(*(G[g][last] - tr[last]['translation'][:2])) < 1.0]
    if not cand: continue
    g = cand[0]
    term = [t for t in term if t in G[g]]
    if len(term) < 3: continue
    d = [float(np.hypot(*(G[g][t] - tr[t]['translation'][:2]))) for t in term]
    other = [min([np.hypot(*(G[h][t] - tr[t]['translation'][:2])) for h in byf[t]], default=99) for t in term]
    if sum(x > 2 for x in d) < 2: continue
    p0, p1 = tr[det[0]]['translation'][:2], tr[last]['translation'][:2]
    C.append(dict(scene=k[0], id=k[1], det=[det[0], last], term=len(term), drift=[round(x, 1) for x in d], walk=round(float(np.hypot(p0[0]-p1[0], p0[1]-p1[1])), 1),
                  dist=round(float(np.hypot(*(np.array(p1) - ego[frames[last]['token']]))), 1)))
C.sort(key=lambda c: (c['dist'] > 20, -c['walk']))
print(len(C)); [print(c) for c in C[:10]]
