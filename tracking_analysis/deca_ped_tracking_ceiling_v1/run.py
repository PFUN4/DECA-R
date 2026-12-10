"""Pedestrian tracking ceiling on nuScenes val with the paper's tracker (pub_test defaults: greedy, max_age=3).
Arms (pedestrian only; evaluated with the official tracking_nips_2019 config restricted to 'pedestrian'):
  BASE        : paper tracker on results_nusc.json (should reproduce pedestrian AMOTA 0.795)
  ORACLE_ID   : identical boxes and scores as BASE; tracking IDs replaced by the GT instance matched within
                2 m (Hungarian on centre distance, per sample). Unmatched boxes keep their tracker ID.
                -> upper bound on what better association alone could give, with these detections.
  ORACLE_DET  : all GT pedestrian boxes (score 1, GT velocity) through the same tracker.
                -> how well the tracker associates with perfect detections."""
import copy, json, os, sys, subprocess
import numpy as np
from scipy.optimize import linear_sum_assignment
from pathlib import Path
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
ROOT = _root()
TRK = ROOT/'PCP-MV/tools/nusc_tracking'
DATA = str(ROOT/'PCP-MV/data/nuscenes')
OUT = _out('deca_ped_tracking_ceiling_v1')
sys.path.insert(0, str(TRK))
from pub_tracker import PubTracker
from pub_test import filter as score_filter

def evaluate(arm):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019')   # registers all 7 class names (needed to load GT)
    cfg.class_names = ['pedestrian']              # evaluate pedestrians only
    TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val',
                 output_dir=str(OUT/arm), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main()

if len(sys.argv) == 3 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2]); sys.exit()

frames = json.load(open(TRK/'res/frames_meta.json'))['frames']
preds = json.load(open(ROOT/'PCP-MV/eval_results/results_nusc.json'))['results']

def track(get_rows):
    tr = PubTracker(max_age=3, hungarian=False)
    out, last = {}, None
    for f in frames:
        if f['first']:
            tr.reset(); last = f['timestamp']
        lag = f['timestamp'] - last; last = f['timestamp']
        res = tr.step_centertrack(get_rows(f['token']), lag)
        out[f['token']] = [dict(sample_token=f['token'], translation=r['translation'], size=r['size'],
                                rotation=r['rotation'], velocity=r['velocity'], tracking_id=str(r['tracking_id']),
                                tracking_name=r['detection_name'], tracking_score=r['detection_score'])
                           for r in res if r['active'] and r['detection_name'] == 'pedestrian']
    return out

def save(arm, results):
    (OUT/arm).mkdir(exist_ok=True)
    meta = dict(use_camera=False, use_lidar=True, use_radar=False, use_map=False, use_external=False)
    json.dump(dict(results=results, meta=meta), open(OUT/arm/'tracking_result.json', 'w'))

# BASE: exactly pub_test's per-frame input (score filter over all classes), pedestrian outputs kept.
base = track(lambda t: score_filter(copy.deepcopy(preds[t])))
save('BASE', base)

# GT pedestrian boxes per sample (devkit loader, same category mapping as the evaluation).
from nuscenes import NuScenes
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
from nuscenes.eval.common.config import config_factory
config_factory('tracking_nips_2019')  # devkit registers tracking class names on config creation
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
gt = load_gt(nusc, 'val', TrackingBox, verbose=False)
gt_ped = {t:[b for b in gt[t] if b.tracking_name == 'pedestrian'] for t in gt.sample_tokens}
assert set(gt_ped) == set(base)

oracle, stats = {}, dict(boxes=0, matched=0)
for t, rows in base.items():
    g = gt_ped[t]; rows = copy.deepcopy(rows)
    if rows and g:
        P = np.array([r['translation'][:2] for r in rows]); G = np.array([b.translation[:2] for b in g])
        D = np.linalg.norm(P[:,None]-G[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[i, j] <= 2.:
                rows[i]['tracking_id'] = 'gt:' + g[j].tracking_id; stats['matched'] += 1
    for r in rows:
        if not r['tracking_id'].startswith('gt:'): r['tracking_id'] = 'trk:' + r['tracking_id']
    stats['boxes'] += len(rows); oracle[t] = rows
save('ORACLE_ID', oracle)
print('ORACLE_ID boxes', stats, flush=True)

def gt_rows(t):
    return [dict(translation=list(b.translation), size=list(b.size), rotation=list(b.rotation),
                 velocity=list(np.nan_to_num(b.velocity)), detection_name='pedestrian', detection_score=1.0)
            for b in gt_ped[t]]
save('ORACLE_DET', track(gt_rows))
del nusc, gt, preds

procs = [subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a],
                          stdout=open(OUT/a/'eval.log', 'w'), stderr=subprocess.STDOUT)
         for a in ('BASE', 'ORACLE_ID', 'ORACLE_DET')]
assert all(p.wait() == 0 for p in procs), 'an evaluation failed'
keys = ['amota', 'amotp', 'recall', 'motar', 'mota', 'motp', 'ids', 'frag', 'tp', 'fp', 'fn']
summary = {}
for a in ('BASE', 'ORACLE_ID', 'ORACLE_DET'):
    m = json.load(open(OUT/a/'metrics_summary.json'))
    summary[a] = {k: m['label_metrics'][k]['pedestrian'] for k in keys}
    print('%-10s ' % a + '  '.join('%s %.4g' % (k, summary[a][k]) for k in keys), flush=True)
json.dump(summary, open(OUT/'summary.json', 'w'), indent=1)
