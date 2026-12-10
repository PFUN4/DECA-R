"""Track rescoring (NOTES.md section 13). Keeps BASE's boxes and IDs (greedy tracker, nuScenes val, pedestrian);
changes only the score of whole tracks. The devkit replaces every box score by its track's mean score anyway, so a track
score is the natural unit. Arms:
  ORACLE_RESCORE : track is "real" if >= 50% of its boxes have a GT pedestrian within 2 m (Hungarian per sample).
                   score = 0.5 + 0.5*mean_score if real else 0.5*mean_score  (every real track above every false one,
                   original order kept inside each group, so the devkit still gets many distinct thresholds).
  HEUR_k         : no GT, no training. score = mean_score * (1 - exp(-n / k)), n = number of boxes in the track.
                   k in {1, 2, 4, 8}; chosen by AMOTA on EVEN scenes, reported on ODD (held out) and full val.
  LOGREG         : logistic regression on track features [log n, mean score, max score, std score,
                   mean constant-velocity residual, mean |velocity|, mean range from scene's mean box position],
                   trained on EVEN scenes with the "real" label (val GT; for the paper this should be train-split
                   tracks), score = P(real). Reported on ODD (held out) and full val (full val includes training scenes).
Every eval reports levels (reachable recall levels of 40) and quality (mean MOTAR over reached levels)."""
import json, sys, subprocess
from collections import defaultdict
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
ROOT = _root(); OUT = _out('deca_ped_track_rescore_v1')
CEIL = ROOT/'deca_ped_tracking_ceiling_v1'; LINK = ROOT/'deca_ped_fragment_linker_v1'
DATA = str(ROOT/'PCP-MV/data/nuscenes')
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
scene_of, pos, ts, sid = {}, {}, {}, -1
for f in frames:
    if f['first']: sid += 1; k = 0
    scene_of[f['token']] = sid; pos[f['token']] = k; ts[f['token']] = f['timestamp']; k += 1

def evaluate(arm, subset):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    outdir = OUT/arm/subset; outdir.mkdir(parents=True, exist_ok=True)
    ev = TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val', output_dir=str(outdir),
                      verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    if subset != 'all':
        want = 0 if subset == 'even' else 1
        def idx(scene_tracks):
            for boxes in list(scene_tracks.values()):
                for b in boxes:
                    if b.sample_token in scene_of: return scene_of[b.sample_token]
            return None
        keep = set()
        for st in set(ev.tracks_gt) | set(ev.tracks_pred):
            i = idx(ev.tracks_gt[st]) if st in ev.tracks_gt else None
            if i is None and st in ev.tracks_pred: i = idx(ev.tracks_pred[st])
            if i is not None and i % 2 == want: keep.add(st)
        ev.tracks_gt = {k: v for k, v in ev.tracks_gt.items() if k in keep}
        ev.tracks_pred = {k: v for k, v in ev.tracks_pred.items() if k in keep}
        print('SUBSET', subset, 'scenes', len(keep), flush=True)
    ev.main(render_curves=False)
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3]); sys.exit()

def run_evals(jobs, par=4):
    pending, live, codes = list(jobs), [], {}
    while pending or live:
        while pending and len(live) < par:
            a, s = pending.pop(0); (OUT/a/s).mkdir(parents=True, exist_ok=True)
            live.append(((a, s), subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a, s],
                         stdout=open(OUT/a/s/'eval.log', 'w'), stderr=subprocess.STDOUT)))
        live[0][1].wait(); codes[live[0][0]] = live[0][1].returncode; live.pop(0)
    bad = {k: c for k, c in codes.items() if c != 0}
    assert not bad, 'evaluation failed: %s' % bad
def metrics(d):
    s = json.load(open(d/'metrics_summary.json'))['label_metrics']
    m = np.array(json.load(open(d/'metrics_details.json'))['pedestrian']['motar'], float)
    r = {k: s[k]['pedestrian'] for k in ['amota', 'amotp', 'recall', 'motar', 'mota', 'ids', 'tp', 'fp', 'fn']}
    r['levels'] = int((~np.isnan(m)).sum()); r['quality'] = float(np.nanmean(m)); return r
def fmt(m): return '  '.join('%s %.4g' % (k, v) for k, v in m.items())

base = json.load(open(CEIL/'BASE/tracking_result.json'))
tracks = defaultdict(list)
for t, rows in base['results'].items():
    for i, r in enumerate(rows): tracks[scene_of[t], str(r['tracking_id'])].append((pos[t], ts[t], t, i))
for v in tracks.values(): v.sort()
keys = list(tracks)

# ---- GT owners -> "real" label per track (used by ORACLE_RESCORE, LOGREG training, and diagnostics)
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
config_factory('tracking_nips_2019')
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
gt = load_gt(nusc, 'val', TrackingBox, verbose=False); del nusc
owned = set()
for t, rows in base['results'].items():
    g = [b for b in gt[t] if b.tracking_name == 'pedestrian']
    if rows and g:
        P = np.array([r['translation'][:2] for r in rows]); G = np.array([b.translation[:2] for b in g])
        D = np.linalg.norm(P[:, None]-G[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[i, j] <= 2.: owned.add((t, i))
del gt
real = np.array([np.mean([(o[2], o[3]) in owned for o in tracks[k]]) >= 0.5 for k in keys])
scene = np.array([k[0] for k in keys]); even = scene % 2 == 0

# ---- track features
scene_centre = {}
for s in set(scene):
    pts = [base['results'][o[2]][o[3]]['translation'][:2] for k in keys if k[0] == s for o in tracks[k]]
    scene_centre[s] = np.mean(pts, axis=0)
F, n_box, mean_sc = [], [], []
for k in keys:
    obs = tracks[k]; rows = [base['results'][o[2]][o[3]] for o in obs]
    sc = np.array([r['tracking_score'] for r in rows]); P = np.array([r['translation'][:2] for r in rows])
    V = np.array([r['velocity'][:2] for r in rows]); T = np.array([o[1] for o in obs])
    res = (np.linalg.norm(P[1:]-P[:-1]-0.5*(V[1:]+V[:-1])*(T[1:]-T[:-1])[:, None], axis=1).mean() if len(obs) > 1 else 1.0)
    F.append([np.log(len(obs)), sc.mean(), sc.max(), sc.std(), min(res, 5.), np.linalg.norm(V, axis=1).mean(),
              np.linalg.norm(P-scene_centre[k[0]], axis=1).mean()])
    n_box.append(len(obs)); mean_sc.append(sc.mean())
F = np.array(F); n_box = np.array(n_box); mean_sc = np.array(mean_sc)
print('TRACKS', len(keys), 'real', int(real.sum()), 'boxes in real tracks',
      int(n_box[real].sum()), 'of', int(n_box.sum()), flush=True)

def write(arm, score):
    res = {t: [dict(r) for r in rows] for t, rows in base['results'].items()}
    for k, s in zip(keys, score):
        for o in tracks[k]: res[o[2]][o[3]]['tracking_score'] = float(s)
    (OUT/arm).mkdir(exist_ok=True)
    json.dump(dict(results=res, meta=base['meta']), open(OUT/arm/'tracking_result.json', 'w'))
def auc(score, mask):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(real[mask], score[mask]))

diag = {'mean_score': {'auc_even': auc(mean_sc, even), 'auc_odd': auc(mean_sc, ~even)}}
write('ORACLE_RESCORE', np.where(real, 0.5 + 0.5*mean_sc, 0.5*mean_sc))
heur = []
for kk in (1, 2, 4, 8):
    s = mean_sc*(1-np.exp(-n_box/kk)); a = 'HEUR_k%d' % kk; write(a, s); heur.append(a)
    diag[a] = {'auc_even': auc(s, even), 'auc_odd': auc(s, ~even)}
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sc_ = StandardScaler().fit(F[even]); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc_.transform(F[even]), real[even])
p = lr.predict_proba(sc_.transform(F))[:, 1]; write('LOGREG', p)
diag['LOGREG'] = {'auc_even(train)': auc(p, even), 'auc_odd': auc(p, ~even),
                  'coef': dict(zip(['log_n', 'mean_sc', 'max_sc', 'std_sc', 'cv_resid', 'speed', 'range'],
                                   map(float, lr.coef_[0])))}
print('DIAG', json.dumps(diag), flush=True)

BASED = {'all': CEIL/'BASE', 'even': LINK/'BASE/even', 'odd': LINK/'BASE/odd'}
run_evals([('ORACLE_RESCORE', 'all'), ('LOGREG', 'odd'), ('LOGREG', 'all')] + [(a, 'even') for a in heur])
res = {'BASE': {s: metrics(d) for s, d in BASED.items()}}
for a in heur:
    res[a] = {'even': metrics(OUT/a/'even')}; print('EVEN %-8s %s' % (a, fmt(res[a]['even'])), flush=True)
chosen = max(heur, key=lambda a: res[a]['even']['amota']); print('CHOSEN (even AMOTA)', chosen, flush=True)
run_evals([(chosen, 'odd'), (chosen, 'all')])
res[chosen].update(odd=metrics(OUT/chosen/'odd'), all=metrics(OUT/chosen/'all'))
res['ORACLE_RESCORE'] = {'all': metrics(OUT/'ORACLE_RESCORE/all')}
res['LOGREG'] = {'odd': metrics(OUT/'LOGREG/odd'), 'all': metrics(OUT/'LOGREG/all')}
for a, s in (('BASE', 'all'), ('ORACLE_RESCORE', 'all'), ('BASE', 'even'), (chosen, 'even'), ('BASE', 'odd'),
             (chosen, 'odd'), ('LOGREG', 'odd'), (chosen, 'all'), ('LOGREG', 'all')):
    print('%-5s %-15s %s' % (s, a, fmt(res[a][s])), flush=True)
json.dump(dict(chosen=chosen, diag=diag, metrics=res), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
