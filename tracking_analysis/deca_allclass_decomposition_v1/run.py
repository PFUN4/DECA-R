"""Step 2 of the publication plan (NOTES.md section 16): does the reach/quality decomposition of the pedestrian
headroom (sections 6-13) hold for the other six nuScenes tracking classes?
BASE = the released tracker output for all classes (PCP-MV/tools/nusc_tracking/res/tracking_result.json; its
pedestrian boxes are identical to deca_ped_tracking_ceiling_v1/BASE, checked) with its official metrics.
A box's owner is the GT box of the SAME class within 2 m (Hungarian per sample and class), as for pedestrians.
Oracle arms, built per class exactly as the pedestrian ones:
  ORACLE_ID      : owned boxes get the owner's ID ('gt:'), others keep their tracker ID ('trk:')     (section 6)
  MERGE          : chain temporally disjoint tracks with the same majority owner into one ID          (section 8)
  DROP           : delete unowned boxes, keep IDs (perfect false-positive removal)                    (section 10)
  ORACLE_RESCORE : track is real if >= 50% of its boxes are owned; score 0.5+0.5*mean if real else
                   0.5*mean (all real tracks above all false ones, order kept inside groups)          (section 13)
Each arm is evaluated once with the official tracking_nips_2019 config (all 7 classes).
Exact identity per class: AMOTA = n*q/40 (n reachable recall levels, q mean MOTAR over them), so
dAMOTA = reach (n-n0)*q0/40 + quality n*(q-q0)/40.
Usage: run.py -> whole experiment;  run.py eval ARM -> one devkit eval."""
import json, sys, subprocess, os
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import os, sys
from pathlib import Path
def _root():
    """Work folder holding PCP-MV/ (code, data/nuscenes, tools/nusc_tracking/res) and the experiment folders, whose
    outputs other experiments read. Set with --root PATH (or $TRACKING_ROOT); child processes inherit it. Default: the
    folder two levels above this script, if it holds PCP-MV/ (the original layout)."""
    if '--root' in sys.argv:
        i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    r = os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]
    r = Path(r).resolve()
    if not (r/'PCP-MV').is_dir(): sys.exit('pass --root PATH: the folder that contains PCP-MV/ (got %s)' % r)
    os.environ['TRACKING_ROOT'] = str(r)
    return r
def _out(name):
    p = _root()/name; p.mkdir(parents=True, exist_ok=True); return p
ROOT = _root(); OUT = _out('deca_allclass_decomposition_v1')
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'
ARMS = ('ORACLE_ID', 'MERGE', 'DROP', 'ORACLE_RESCORE')
PAR = int(os.environ.get('PAR', 3))          # all-class evals are heavier than pedestrian-only; 50 GB workspace

def evaluate(arm):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019')
    TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val',
                 output_dir=str(OUT/arm), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main()
if len(sys.argv) == 3 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2]); sys.exit()

base = json.load(open(REL/'tracking_result.json'))
frames = json.load(open(REL/'frames_meta.json'))['frames']
scene_of, pos, sid = {}, {}, -1
for f in frames:
    if f['first']: sid += 1; k = 0
    scene_of[f['token']] = sid; pos[f['token']] = k; k += 1

from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
config_factory('tracking_nips_2019')
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
gt = load_gt(nusc, 'val', TrackingBox, verbose=False); del nusc

owner = {}                                          # (token, row) -> GT instance id, same class within 2 m
for t, rows in base['results'].items():
    for c in {r['tracking_name'] for r in rows}:
        ri = [i for i, r in enumerate(rows) if r['tracking_name'] == c]
        g = [b for b in gt[t] if b.tracking_name == c]
        if not g: continue
        P = np.array([rows[i]['translation'][:2] for i in ri]); G = np.array([b.translation[:2] for b in g])
        D = np.linalg.norm(P[:, None]-G[None], axis=2)
        for a, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[a, j] <= 2.: owner[t, ri[a]] = g[j].tracking_id
del gt

tracks = defaultdict(list)                          # (scene, class, tid) -> sorted [(frame, token, row)]
for t, rows in base['results'].items():
    for i, r in enumerate(rows): tracks[scene_of[t], r['tracking_name'], str(r['tracking_id'])].append((pos[t], t, i))
for v in tracks.values(): v.sort()

def copy_rows(): return {t: [dict(r) for r in rows] for t, rows in base['results'].items()}
def save(arm, res):
    (OUT/arm).mkdir(exist_ok=True)
    json.dump(dict(results=res, meta=base['meta']), open(OUT/arm/'tracking_result.json', 'w'))

# ORACLE_ID
res = copy_rows()
for t, rows in res.items():
    for i, r in enumerate(rows):
        r['tracking_id'] = 'gt:' + owner[t, i] if (t, i) in owner else 'trk:%s' % r['tracking_id']
save('ORACLE_ID', res)

# MERGE (same greedy chaining as deca_ped_fragment_oracle_v1, per scene and class)
res = copy_rows(); by_owner = defaultdict(list); gaps = Counter()
for k, obs in tracks.items():
    votes = Counter(owner[t, i] for _, t, i in obs if (t, i) in owner)
    if votes: by_owner[k[0], k[1], votes.most_common(1)[0][0]].append(k)
label = {k: '%s:%s' % (k[1], k[2]) for k in tracks}
for _, ks in by_owner.items():
    ks.sort(key=lambda k: tracks[k][0][0]); chains = []
    for k in ks:
        first, last = tracks[k][0][0], tracks[k][-1][0]
        for ch in chains:
            if ch[1] < first: gaps[k[1]] += 1; label[k] = ch[0]; ch[1] = last; break
        else: chains.append([label[k], last])
for k, obs in tracks.items():
    for _, t, i in obs: res[t][i]['tracking_id'] = label[k]
save('MERGE', res)

# DROP
save('DROP', {t: [dict(r) for i, r in enumerate(rows) if (t, i) in owner] for t, rows in base['results'].items()})

# ORACLE_RESCORE
res = copy_rows(); n_real = Counter(); n_tr = Counter()
for k, obs in tracks.items():
    real = np.mean([(t, i) in owner for _, t, i in obs]) >= 0.5
    m = float(np.mean([base['results'][t][i]['tracking_score'] for _, t, i in obs]))
    n_real[k[1]] += int(real); n_tr[k[1]] += 1
    for _, t, i in obs: res[t][i]['tracking_score'] = 0.5 + 0.5*m if real else 0.5*m
save('ORACLE_RESCORE', res)
owned = Counter(base['results'][t][i]['tracking_name'] for t, i in owner)
allb = Counter(r['tracking_name'] for rows in base['results'].values() for r in rows)
struct = {c: dict(boxes=allb[c], owned=owned[c], tracks=n_tr[c], real_tracks=n_real[c], merge_joins=gaps[c]) for c in allb}
print('STRUCTURE', json.dumps(struct), flush=True)

# ---- evaluations, at most PAR at once
pending, live, codes = list(ARMS), [], {}
while pending or live:
    while pending and len(live) < PAR:
        a = pending.pop(0)
        live.append((a, subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a],
                                         stdout=open(OUT/a/'eval.log', 'w'), stderr=subprocess.STDOUT)))
    live[0][1].wait(); codes[live[0][0]] = live[0][1].returncode; live.pop(0)
assert all(c == 0 for c in codes.values()), 'evaluation failed: %s' % codes

def load(d):
    s = json.load(open(d/'metrics_summary.json'))['label_metrics']; det = json.load(open(d/'metrics_details.json'))
    out = {}
    for c in s['amota']:
        mo = np.array(det[c]['motar'], float); n = int((~np.isnan(mo)).sum())
        out[c] = dict(amota=s['amota'][c], levels=n, quality=float(np.nanmean(mo)) if n else 0., ids=s['ids'][c],
                      fp=s['fp'][c], fn=s['fn'][c], recall=s['recall'][c])
    return out
M = {'BASE': load(REL)}
assert abs(M['BASE']['pedestrian']['amota'] - 0.7946364779394062) < 1e-9
for a in ARMS: M[a] = load(OUT/a)
dec = {}
for a in ARMS:
    dec[a] = {}
    for c, b in M['BASE'].items():
        r = M[a][c]; reach = (r['levels']-b['levels'])*b['quality']/40; qual = r['levels']*(r['quality']-b['quality'])/40
        dec[a][c] = dict(delta=100*(r['amota']-b['amota']), reach=100*reach, quality=100*qual)
        assert abs(reach + qual - (r['amota']-b['amota'])) < 1e-6
for c in M['BASE']:
    b = M['BASE'][c]
    print('%-11s BASE %.2f (levels %d, q %.4f, IDs %d)  ' % (c, 100*b['amota'], b['levels'], b['quality'], b['ids']) +
          '  '.join('%s %+.2f=%+.2f%+.2f' % (a, dec[a][c]['delta'], dec[a][c]['reach'], dec[a][c]['quality']) for a in ARMS),
          flush=True)
json.dump(dict(structure=struct, metrics=M, decomposition=dec), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
