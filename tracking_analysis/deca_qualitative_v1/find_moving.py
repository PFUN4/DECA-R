"""Find a val pedestrian example for the qualitative figure: Kalman tracker (deca_second_tracker_v1) KF track with an
interior gap of 2-4 frames that the evaluator fills with boxes within 2 m of a ground-truth pedestrian, and that ends
with KF_PRED's own predicted boxes (same tracker, same ids) farther than 2 m from every ground-truth pedestrian."""
import json, numpy as np, pickle
from pathlib import Path
R = Path('/home/local/data/friday'); V = R/'PCP-MV/data/nuscenes/v1.0-trainval'
frames = json.load(open(R/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
order, scene, si = {}, {}, -1
for i, f in enumerate(frames):
    if f['first']: si += 1
    order[f['token']] = i; scene[f['token']] = si
toks = [f['token'] for f in frames]
cat = {c['token']: c['name'] for c in json.load(open(V/'category.json'))}
inst = {i['token']: cat[i['category_token']] for i in json.load(open(V/'instance.json'))}
GT = {}
for a in json.load(open(V/'sample_annotation.json')):
    if a['sample_token'] in order and inst[a['instance_token']].startswith('human.pedestrian') and a['num_lidar_pts'] + a['num_radar_pts'] > 0:
        GT.setdefault(a['sample_token'], []).append(a)
ego = {}
for x in pickle.load(open(R/'PCP-MV/data/nuscenes/nuscenes_infos_val.pkl', 'rb'))['infos']: ego[x['token']] = np.array(x['ego2global_translation'][:2])
def near(tok, p):
    g = GT.get(tok, []); return min([np.hypot(*(np.array(a['translation'][:2]) - p)) for a in g], default=99)
def tracks(path):
    T = {}
    for tok, rows in json.load(open(path))['results'].items():
        for r in rows:
            if r['tracking_name'] == 'pedestrian': T.setdefault((scene[tok], r['tracking_id']), {})[order[tok]] = r
    return T
KF = tracks(R/'deca_second_tracker_v1/KF/tracking_result.json'); KP = tracks(R/'deca_second_tracker_v1/KF_PRED/tracking_result.json')
C = []
for k, tr in KF.items():
    fr = sorted(tr)
    if len(fr) < 8 or k not in KP: continue
    if sum(b - a > 1 for a, b in zip(fr, fr[1:])) > 2: continue
    if np.hypot(*(np.array(tr[fr[0]]['translation'][:2]) - np.array(tr[fr[-1]]['translation'][:2]))) < 5: continue
    last = fr[-1]; term = [t for t in KP[k] if t > last]
    if not term: continue
    tfp = [near(toks[t], np.array(KP[k][t]['translation'][:2])) > 2 for t in term]
    if not all(tfp): continue
    for a, b in zip(fr, fr[1:]):
        g = b - a - 1
        if not 2 <= g <= 4: continue
        pa, pb = np.array(tr[a]['translation'][:2]), np.array(tr[b]['translation'][:2])
        ok = all(near(toks[t], pa + (b - t)/(b - a)*(pa - pa) + (1 - (b - t)/(b - a))*(pb - pa)) <= 1.0 and near(toks[t], (1-(b-t)/(b-a))*pa + (b-t)/(b-a)*pb) <= 1.0 for t in range(a + 1, b))
        if not ok: continue
        d = np.hypot(*(pa - ego[toks[a]]))
        C.append(dict(scene=k[0], id=k[1], gap=[a, b], len=len(fr), term=len(term), dist=float(d),
                      score=float(np.mean([r['tracking_score'] for r in tr.values()])), first=fr[0], last=last, tok=toks[a]))
C.sort(key=lambda c: (c['dist'] > 20, -c['score']))
print(len(C)); [print(c) for c in C[:15]]
json.dump(C, open('candidates_moving.json', 'w'), indent=1)
