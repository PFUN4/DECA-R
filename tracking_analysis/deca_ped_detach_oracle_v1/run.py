"""DETACH check: how much of the ORACLE_ID gain (section 6/8 of NOTES.md) is box purity rather than identity?
All arms start from BASE (greedy tracker, nuScenes val, pedestrians). A box's GT owner is the pedestrian within 2 m
(Hungarian per sample), as before. "Unowned" boxes have no GT pedestrian within 2 m.
  DETACH             : keep BASE IDs; move each track's unowned boxes to a separate ID ('u:' + BASE ID). No identity info.
  MERGE_DETACH       : MERGE labels (section 8), plus DETACH of unowned boxes.
  SPLIT_MERGE_DETACH : SPLIT_MERGE labels, plus DETACH (should be close to ORACLE_ID 0.880).
  DROP               : keep BASE IDs; delete unowned boxes (reference: perfect FP removal, a detection-side bound).
"""
import json, sys, subprocess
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
ROOT = _root(); OUT = _out('deca_ped_detach_oracle_v1')
FRAG = ROOT/'deca_ped_fragment_oracle_v1'
CEIL = ROOT/'deca_ped_tracking_ceiling_v1'
DATA = str(ROOT/'PCP-MV/data/nuscenes')

def evaluate(arm):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val',
                 output_dir=str(OUT/arm), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main()
if len(sys.argv) == 3 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2]); sys.exit()

base = json.load(open(CEIL/'BASE/tracking_result.json'))
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
config_factory('tracking_nips_2019')
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
gt = load_gt(nusc, 'val', TrackingBox, verbose=False)
del nusc

# Scene index and frame position for every sample, from the tracker's own frame order.
scene_of, pos, sid = {}, {}, -1
for f in frames:
    if f['first']: sid += 1; k = 0
    scene_of[f['token']] = sid; pos[f['token']] = k; k += 1

# GT owner of every BASE box.
owner = {}
for t, rows in base['results'].items():
    g = [b for b in gt[t] if b.tracking_name == 'pedestrian']
    if rows and g:
        P = np.array([r['translation'][:2] for r in rows]); G = np.array([b.translation[:2] for b in g])
        D = np.linalg.norm(P[:, None]-G[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[i, j] <= 2.: owner[t, i] = g[j].tracking_id

# Track -> chronological list of (frame position, token, row index); IDs are unique per scene in BASE.
tracks = defaultdict(list)
for t, rows in base['results'].items():
    for i, r in enumerate(rows):
        tracks[scene_of[t], r['tracking_id']].append((pos[t], t, i))
for v in tracks.values(): v.sort()

def split(tr):
    segs = {}
    for key, obs in tracks.items():
        cur, n = None, 0
        for p, t, i in obs:
            o = owner.get((t, i))
            if o is not None and cur is not None and o != cur: n += 1
            if o is not None: cur = o
            segs.setdefault((key, n), []).append((p, t, i))
    return segs

def merge(segs):
    """Chain segments with the same majority GT owner if they do not overlap in time. Returns label map."""
    by_owner, label, gaps = defaultdict(list), {}, []
    for sk, obs in segs.items():
        votes = Counter(owner[t, i] for _, t, i in obs if (t, i) in owner)
        if votes: by_owner[sk[0][0], votes.most_common(1)[0][0]].append(sk)
        label[sk] = 'seg:%s:%s:%s' % (sk[0][0], sk[0][1], sk[1])
    for (scene, g), sks in by_owner.items():
        sks.sort(key=lambda s: segs[s][0][0]); chains = []          # chains: [label, last_pos]
        for s in sks:
            first, last = segs[s][0][0], segs[s][-1][0]
            for ch in chains:
                if ch[1] < first:
                    gaps.append(first-ch[1]-1); label[s] = ch[0]; ch[1] = last; break
            else:
                chains.append([label[s], last])
    return label, gaps

def write(arm, segs, label, detach=False, drop=False):
    res = {t: [dict(r) for r in rows] for t, rows in base['results'].items()}
    for sk, obs in segs.items():
        for _, t, i in obs:
            if (t, i) in owner: res[t][i]['tracking_id'] = label[sk]
            elif detach: res[t][i]['tracking_id'] = 'u:' + str(base['results'][t][i]['tracking_id'])
            else: res[t][i]['tracking_id'] = label[sk]
    if drop:
        res = {t: [r for i, r in enumerate(rows) if (t, i) in owner] for t, rows in res.items()}
    (OUT/arm).mkdir(exist_ok=True)
    json.dump(dict(results=res, meta=base['meta']), open(OUT/arm/'tracking_result.json', 'w'))

whole = {(k, 0): v for k, v in tracks.items()}
ident = {sk: str(base['results'][v[0][1]][v[0][2]]['tracking_id']) for sk, v in whole.items()}
write('DETACH', whole, ident, detach=True)
write('DROP', whole, ident, drop=True)
lab_m, _ = merge(whole); write('MERGE_DETACH', whole, lab_m, detach=True)
segs = split(None)
lab_sm, _ = merge(segs); write('SPLIT_MERGE_DETACH', segs, lab_sm, detach=True)
n_box = sum(len(r) for r in base['results'].values())
stats = dict(boxes=n_box, owned=len(owner), unowned=n_box-len(owner),
             tracks_with_unowned=sum(any((t, i) not in owner for _, t, i in v) for v in tracks.values()),
             tracks_all_unowned=sum(all((t, i) not in owner for _, t, i in v) for v in tracks.values()),
             tracks=len(tracks))
print('STRUCTURE', json.dumps(stats), flush=True)

arms = ('DETACH', 'MERGE_DETACH', 'SPLIT_MERGE_DETACH', 'DROP')
procs = [subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a],
                          stdout=open(OUT/a/'eval.log', 'w'), stderr=subprocess.STDOUT) for a in arms]
codes = [p.wait() for p in procs]
assert all(c == 0 for c in codes), 'evaluation failed: %s' % dict(zip(arms, codes))
keys = ['amota', 'amotp', 'recall', 'motar', 'mota', 'ids', 'frag', 'tp', 'fp', 'fn']
summary = dict(structure=stats)
src = {'BASE': CEIL, 'ORACLE_ID': CEIL, 'MERGE': FRAG, 'SPLIT_MERGE': FRAG}
for a in ('BASE', 'MERGE', 'SPLIT_MERGE', 'ORACLE_ID') + arms:
    m = json.load(open(src.get(a, OUT)/a/'metrics_summary.json'))
    summary[a] = {k: m['label_metrics'][k]['pedestrian'] for k in keys}
    print('%-19s ' % a + '  '.join('%s %.4g' % (k, summary[a][k]) for k in keys), flush=True)
json.dump(summary, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
