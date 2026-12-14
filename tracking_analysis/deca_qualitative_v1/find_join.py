"""Find a val pedestrian join of the rule linker (deca_gapfill_v1/VAL_HEUR) that connects two FALSE fragments of the
released tracker (PCP-MV): the linker relabels the later fragment with the earlier id; a fragment is false when on most
of its frames no ground-truth pedestrian (with sensor points) lies within 2 m. Reports the gap the evaluator then fills."""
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
GT = defaultdict(list)
for a in json.load(open(V/'sample_annotation.json')):
    if a['sample_token'] in order and inst[a['instance_token']].startswith('human.pedestrian') and a['num_lidar_pts'] + a['num_radar_pts'] > 0:
        GT[a['sample_token']].append(np.array(a['translation'][:2]))
ego = {x['token']: np.array(x['ego2global_translation'][:2]) for x in pickle.load(open(R/'PCP-MV/data/nuscenes/nuscenes_infos_val.pkl', 'rb'))['infos']}
base = json.load(open(R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json'))['results']
heur = json.load(open(R/'deca_gapfill_v1/VAL_HEUR/tracking_result.json'))['results']
B, H = defaultdict(dict), defaultdict(set)
for tok in base:
    hk = {tuple(np.round(r['translation'], 3)): r['tracking_id'] for r in heur[tok] if r['tracking_name'] == 'pedestrian'}
    for r in base[tok]:
        if r['tracking_name'] != 'pedestrian': continue
        k = (scene[tok], r['tracking_id']); B[k][order[tok]] = r
        h = hk.get(tuple(np.round(r['translation'], 3)))
        if h is not None: H[(scene[tok], h)].add(r['tracking_id'])
def false(k):
    tr = B[k]; return np.mean([min([np.hypot(*(np.array(r['translation'][:2]) - g)) for g in GT[frames[t]['token']]], default=99) > 2 for t, r in tr.items()]) > 0.5
C = []
for (s, h), ids in H.items():
    if len(ids) != 2: continue
    a, b = sorted(((s, i) for i in ids), key=lambda k: min(B[k]))
    if max(B[a]) >= min(B[b]) or not (false(a) and false(b)): continue
    gap = min(B[b]) - max(B[a]) - 1
    if gap < 1: continue
    t0 = max(B[a]); d = float(np.hypot(*(np.array(B[a][t0]['translation'][:2]) - ego[frames[t0]['token']])))
    C.append(dict(scene=s, a=a[1], b=b[1], la=len(B[a]), lb=len(B[b]), gap=gap, dist=round(d, 1), t0=t0 - min(i for i, f in enumerate(frames) if scene[f['token']] == s),
                  score=round(float(np.mean([r['tracking_score'] for r in list(B[a].values()) + list(B[b].values())])), 3)))
C.sort(key=lambda c: (c['dist'] > 15, -(c['la'] + c['lb'])))
print(len(C)); [print(c) for c in C[:12]]
json.dump(C, open('candidates_join.json', 'w'), indent=1)
