"""Count the boxes the nuScenes devkit would interpolate into each submission (interior gaps of each predicted track),
per tracker/detector, to test whether I1-I0 tracks the share of evaluator-filled boxes."""
import json, collections, sys
from pathlib import Path
R = Path('/home/local/data/friday')
smp = json.load(open(R/'PCP-MV/data/nuscenes/v1.0-trainval/sample.json'))
by_scene = collections.defaultdict(list)
for s in smp: by_scene[s['scene_token']].append((s['timestamp'], s['token']))
IDX = {}
for sc, l in by_scene.items():
    for i, (_, tok) in enumerate(sorted(l)): IDX[tok] = (sc, i)
SUB = {'Released greedy / PCP-MV': R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json',
       'Kalman / PCP-MV': R/'deca_second_tracker_v1/KF/tracking_result.json',
       'Kalman+own boxes / PCP-MV': R/'deca_second_tracker_v1/KF_PRED/tracking_result.json',
       'Released greedy / CenterPoint': R/'deca_second_detector_v1/PUB/tracking_result.json',
       'Kalman / CenterPoint': R/'deca_second_detector_v1/KF/tracking_result.json',
       'Kalman+own boxes / CenterPoint': R/'deca_second_detector_v1/KF_PRED/tracking_result.json',
       'Fast-Poly / CenterPoint': R/'deca_fastpoly_v1/FP/tracking_result.json',
       '3DMOTFormer / CenterPoint': R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'}
for t in ('PM', 'ST', 'MC'):
    p = R/'deca_published_trackers_v1'/t/'tracking_result.json'
    if p.exists(): SUB[{'PM': 'Poly-MOT', 'ST': 'SimpleTrack', 'MC': 'MCTrack'}[t] + ' / CenterPoint'] = p
out = {}
for name, p in SUB.items():
    res = json.load(open(p))['results']
    tr = collections.defaultdict(set); n = 0; ped = collections.Counter()
    for tok, rows in res.items():
        sc, i = IDX[tok]
        for r in rows:
            tr[(sc, r['tracking_name'], r['tracking_id'])].add(i); n += 1
    fill = collections.Counter()
    for (sc, c, _), s in tr.items(): fill[c] += max(s) - min(s) + 1 - len(s)
    tot = sum(fill.values())
    out[name] = dict(submitted=n, filled=tot, share=tot/(n+tot), by_class=dict(fill))
    print('%-34s submitted %8d  filled %7d  share %.3f  ped filled %d' % (name, n, tot, tot/(n+tot), fill['pedestrian']), flush=True)
    del res, tr
json.dump(out, open(Path(__file__).parent/'summary.json', 'w'), indent=1)
