"""Step 3a of the publication plan (NOTES.md section 17): learned gap-filling across track fragments, all classes.
Sections 15-16: most of the tracking headroom is reach, and what produces it is joining fragments of one object so the
devkit fills the gap (interpolation). The heuristic linker (section 12) joins by a constant-velocity distance rule;
only 27% of its joins were the same person. This experiment learns WHICH fragments to join, with no tuning on val:
  * TRAIN = the 32 nuScenes train scenes with PCP-MV detections (TRAIN32). The released tracker (greedy, max_age 3,
    pub_test score filter) is run on them exactly as on val.
  * Candidates: track X ends, track Y of the same class starts g in [0, GMAX] empty frames later in the same scene, and
    the constant-velocity miss distance d <= DGATE * sqrt(1 + g).
  * Label (train only): X and Y have the same majority GT owner (same class within 2 m, Hungarian per sample).
  * Model: gradient-boosted trees on geometry/motion/score/length/competition features + class one-hot.
  * Linking: Hungarian per scene and class on cost -log p, pairs with p >= TAU; chains get one ID.
  * TAU is chosen by official AMOTA (mean over the 7 classes) on TRAIN32, using out-of-fold probabilities
    (4 folds by scene). The final model is fit on all of TRAIN32 and applied once to val.
Val reports (official devkit, all classes): BASE, heuristic linker (section 12 rule, G6_D1, all classes) and the
learned linker, each with prediction interpolation on (official) and off (section 15 control).
Usage: run.py -> whole experiment;  run.py eval ARM SPLIT INTERP -> one devkit eval (SPLIT train|val, INTERP 1|0)."""
import os, sys
from pathlib import Path
def _root():
    """Work folder holding PCP-MV/ and the experiment folders. --root PATH or $TRACKING_ROOT; default: two levels up."""
    if '--root' in sys.argv:
        i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    r = Path(os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]).resolve()
    if not (r/'PCP-MV').is_dir(): sys.exit('pass --root PATH: the folder that contains PCP-MV/ (got %s)' % r)
    os.environ['TRACKING_ROOT'] = str(r); return r
def _out(name):
    p = _root()/name; p.mkdir(parents=True, exist_ok=True); return p
ROOT = _root(); OUT = _out('deca_gapfill_v1')
import json, copy, subprocess
from collections import defaultdict, Counter
import numpy as np
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
GMAX, DGATE, SEED = 10, 3.0, 20261210
TAUS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

def evaluate(arm, split, interp):
    import nuscenes.eval.tracking.evaluate as E
    import nuscenes.eval.tracking.loaders as TL
    import nuscenes.eval.common.loaders as CL
    from nuscenes.eval.common.config import config_factory
    if split == 'train':                       # official devkit, restricted to the TRAIN32 scenes
        import nuscenes.utils.splits as S
        names = json.load(open(OUT/'train32_scenes.json'))
        def splits(verbose=False):
            d = S.create_splits_scenes(); d['train'] = list(names); return d
        CL.create_splits_scenes = splits; TL.create_splits_scenes = splits
    if not interp:                             # section 15 control: no interpolation of predictions (GT unchanged)
        orig = TL.create_tracks
        def create_tracks(all_boxes, nusc, eval_split, gt):
            if gt: return orig(all_boxes, nusc, eval_split, gt)
            keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t
            try: return orig(all_boxes, nusc, eval_split, gt)
            finally: TL.interpolate_tracks = keep
        E.create_tracks = create_tracks
    cfg = config_factory('tracking_nips_2019')
    outdir = OUT/arm/('%s_I%d' % (split, interp)); outdir.mkdir(parents=True, exist_ok=True)
    E.TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set=split, output_dir=str(outdir),
                   verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main(render_curves=False)
if len(sys.argv) == 5 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()

def run_evals(jobs, par):
    """jobs: (arm, split, interp); skips finished ones (resume)."""
    pending, live, codes = list(jobs), [], {}
    while pending or live:
        while pending and len(live) < par:
            a, s, i = pending.pop(0); d = OUT/a/('%s_I%d' % (s, i)); d.mkdir(parents=True, exist_ok=True)
            if (d/'metrics_summary.json').exists(): continue
            live.append(((a, s, i), subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a, s, str(i)],
                                                    stdout=open(d/'eval.log', 'w'), stderr=subprocess.STDOUT)))
        if not live: continue
        live[0][1].wait(); codes[live[0][0]] = live[0][1].returncode; live.pop(0)
    bad = {k: c for k, c in codes.items() if c != 0}
    assert not bad, 'evaluation failed: %s' % bad
def metrics(d):
    s = json.load(open(d/'metrics_summary.json'))['label_metrics']; det = json.load(open(d/'metrics_details.json'))
    out = {}
    for c in CLASSES:
        mo = np.array(det[c]['motar'], float); n = int((~np.isnan(mo)).sum())
        out[c] = dict(amota=s['amota'][c], levels=n, quality=float(np.nanmean(mo)) if n else 0., ids=s['ids'][c],
                      fp=s['fp'][c], fn=s['fn'][c])
    out['mean'] = dict(amota=float(np.mean([out[c]['amota'] for c in CLASSES])))
    return out

# ------------------------------------------------------------------ data: TRAIN32 tracks (released tracker) and val BASE
sys.path.insert(0, str(ROOT/'PCP-MV/tools/nusc_tracking'))
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
from pub_tracker import PubTracker
from pub_test import filter as score_filter
import trainio
base_val = json.load(open(REL/'tracking_result.json')); META = base_val['meta']
train_scenes = trainio.load_inputs(ROOT)
json.dump([s['name'] for s in train_scenes], open(OUT/'train32_scenes.json', 'w'))
KEYS = ('sample_token', 'translation', 'size', 'rotation', 'velocity', 'detection_name', 'detection_score')
train_res, train_frames = {}, []                   # frames: (token, scene index, frame index, time s)
for si, s in enumerate(train_scenes):
    tr = PubTracker(max_age=3, hungarian=False); tr.reset(); last = None
    for fi, f in enumerate(s['frames']):
        t = f['timestamp']*1e-6; lag = 0. if last is None else t - last; last = t
        rows = score_filter([{k: copy.deepcopy(r[k]) for k in KEYS} for r in f['rows']])
        res = tr.step_centertrack(rows, lag)
        train_res[f['token']] = [dict(sample_token=f['token'], translation=r['translation'], size=r['size'],
                                      rotation=r['rotation'], velocity=r['velocity'], tracking_id=str(r['tracking_id']),
                                      tracking_name=r['detection_name'], tracking_score=r['detection_score'])
                                 for r in res if r['active'] and r['detection_name'] in CLASSES]
        train_frames.append((f['token'], si, fi, t))
(OUT/'TRAIN_BASE').mkdir(exist_ok=True)
json.dump(dict(results=train_res, meta=META), open(OUT/'TRAIN_BASE/tracking_result.json', 'w'))
val_frames, si = [], -1
for f in json.load(open(REL/'frames_meta.json'))['frames']:
    if f['first']: si += 1; fi = 0
    val_frames.append((f['token'], si, fi, f['timestamp'])); fi += 1
print('TRAIN32 scenes', len(train_scenes), 'frames', len(train_frames), 'boxes', sum(map(len, train_res.values())), flush=True)

# ------------------------------------------------------------------ GT owners (train: labels; val: reporting only)
from scipy.optimize import linear_sum_assignment
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
import nuscenes.eval.common.loaders as CL, nuscenes.utils.splits as S
config_factory('tracking_nips_2019')
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
_names = [s['name'] for s in train_scenes]
def _splits(verbose=False):
    d = S.create_splits_scenes(); d['train'] = _names; return d
CL.create_splits_scenes = _splits
gt_train = load_gt(nusc, 'train', TrackingBox, verbose=False); gt_val = load_gt(nusc, 'val', TrackingBox, verbose=False)
del nusc
def owners(results, gt):
    own = {}
    for t, rows in results.items():
        for c in {r['tracking_name'] for r in rows}:
            ri = [i for i, r in enumerate(rows) if r['tracking_name'] == c]; g = [b for b in gt[t] if b.tracking_name == c]
            if not g: continue
            D = np.linalg.norm(np.array([rows[i]['translation'][:2] for i in ri])[:, None] -
                               np.array([b.translation[:2] for b in g])[None], axis=2)
            for a, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
                if D[a, j] <= 2.: own[t, ri[a]] = g[j].tracking_id
    return own
own_train, own_val = owners(train_res, gt_train), owners(base_val['results'], gt_val)
del gt_train, gt_val

# ------------------------------------------------------------------ tracks, candidates, features
def yaw(q): w, x, y, z = q; return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
def build(results, frames, own):
    info = {t: (s, f, ts) for t, s, f, ts in frames}
    tracks = defaultdict(list)
    for t, rows in results.items():
        s, f, ts = info[t]
        for i, r in enumerate(rows): tracks[s, r['tracking_name'], r['tracking_id']].append((f, ts, t, i))
    for v in tracks.values(): v.sort()
    major = {}
    for k, obs in tracks.items():
        c = Counter(own[o[2], o[3]] for o in obs if (o[2], o[3]) in own)
        major[k] = c.most_common(1)[0][0] if c else None
    cands = []                                         # (kx, ky, g, features)
    by = defaultdict(list)
    for k in tracks: by[k[0], k[1]].append(k)
    for (s, c), ks in by.items():
        for kx in ks:
            ox = tracks[kx][-1]; rx = results[ox[2]][ox[3]]
            px, vx = np.array(rx['translation'][:2]), np.array(rx['velocity'][:2])
            for ky in ks:
                oy = tracks[ky][0]; g = oy[0] - ox[0] - 1
                if ky == kx or g < 0 or g > GMAX: continue
                ry = results[oy[2]][oy[3]]; py, vy = np.array(ry['translation'][:2]), np.array(ry['velocity'][:2])
                dt = oy[1] - ox[1]; d = float(np.linalg.norm(py - (px + 0.5*(vx + vy)*dt)))
                if d > DGATE*np.sqrt(1 + g): continue
                sx, sy = np.linalg.norm(vx), np.linalg.norm(vy)
                cosv = float(vx @ vy/(sx*sy)) if sx > 0.3 and sy > 0.3 else 1.
                dyaw = abs((yaw(rx['rotation']) - yaw(ry['rotation']) + np.pi) % (2*np.pi) - np.pi)
                scx = [results[o[2]][o[3]]['tracking_score'] for o in tracks[kx]]
                scy = [results[o[2]][o[3]]['tracking_score'] for o in tracks[ky]]
                feat = [g, dt, d, d/np.sqrt(1 + g), float(np.linalg.norm(py - px)), sx, sy, float(np.linalg.norm(vx - vy)),
                        cosv, min(dyaw, np.pi - dyaw), float(np.log(np.prod(ry['size'])/np.prod(rx['size']))),
                        np.log(len(scx)), np.log(len(scy)), np.mean(scx), np.mean(scy), scx[-1], scy[0]] + \
                       [float(c == cc) for cc in CLASSES]
                cands.append([kx, ky, g, feat])
    dx, dy = defaultdict(list), defaultdict(list)       # competition: candidates per end/start and rank of d among them
    for cd in cands: dx[cd[0]].append(cd[3][2]); dy[cd[1]].append(cd[3][2])
    for v in list(dx.values()) + list(dy.values()): v.sort()
    for cd in cands:
        cd[3] = cd[3] + [len(dx[cd[0]]), len(dy[cd[1]]), dx[cd[0]].index(cd[3][2]), dy[cd[1]].index(cd[3][2])]
    y = np.array([major[a] is not None and major[a] == major[b] for a, b, _, _ in cands])
    return tracks, major, cands, np.array([c[3] for c in cands], float), y
FEATS = ['gap', 'dt', 'cv_miss', 'cv_miss_norm', 'jump', 'speed_x', 'speed_y', 'dv', 'cos_v', 'dyaw', 'log_vol_ratio',
         'log_len_x', 'log_len_y', 'mean_sc_x', 'mean_sc_y', 'last_sc_x', 'first_sc_y'] + ['is_' + c for c in CLASSES] + \
        ['n_cand_x', 'n_cand_y', 'rank_x', 'rank_y']
trk_tr, maj_tr, cand_tr, X_tr, y_tr = build(train_res, train_frames, own_train)
trk_va, maj_va, cand_va, X_va, y_va = build(base_val['results'], val_frames, own_val)
cls_tr = np.array([c[0][1] for c in cand_tr]); cls_va = np.array([c[0][1] for c in cand_va])
print('CANDIDATES train %d (pos %d)  val %d (pos %d, for reporting only)' % (len(y_tr), y_tr.sum(), len(y_va), y_va.sum()),
      flush=True)

# ------------------------------------------------------------------ model; out-of-fold probabilities on TRAIN32
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
def model(): return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                                   min_samples_leaf=20, random_state=SEED)
scene_tr = np.array([c[0][0] for c in cand_tr]); fold = scene_tr % 4
p_oof = np.zeros(len(y_tr))
for k in range(4):
    m = model().fit(X_tr[fold != k], y_tr[fold != k]); p_oof[fold == k] = m.predict_proba(X_tr[fold == k])[:, 1]
final = model().fit(X_tr, y_tr); p_va = final.predict_proba(X_va)[:, 1]
def scores(y, p, cls):
    r = {}
    for c in CLASSES + ['all']:
        m = np.ones(len(y), bool) if c == 'all' else cls == c
        r[c] = dict(n=int(m.sum()), pos=int(y[m].sum()),
                    auc=float(roc_auc_score(y[m], p[m])) if 0 < y[m].sum() < m.sum() else None,
                    ap=float(average_precision_score(y[m], p[m])) if y[m].sum() else None)
    return r
diag = dict(train_oof=scores(y_tr, p_oof, cls_tr), val=scores(y_va, p_va, cls_va))
# heuristic rule of section 12 as a probability: admissible if d <= 1 m * sqrt(1+g) and g <= 6
heur = lambda X: ((X[:, 3] <= 1.0) & (X[:, 0] <= 6)).astype(float)*(1 - np.minimum(X[:, 3], 1.)/2)   # cost order = d/thr
diag['val_heuristic'] = scores(y_va, heur(X_va), cls_va)
print('DIAG', json.dumps({k: {c: v[c] for c in ('pedestrian', 'car', 'all')} for k, v in diag.items()}), flush=True)

# ------------------------------------------------------------------ linking and writing
def link(results, tracks, cands, p, tau):
    label = {k: '%s:%s' % (k[1], k[2]) for k in tracks}; by = defaultdict(list); joins = []
    for j, (kx, ky, g, _) in enumerate(cands):
        if p[j] >= tau and p[j] > 0: by[kx[0], kx[1]].append(j)
    succ = {}
    for _, js in by.items():
        ends = sorted({cands[j][0] for j in js}); starts = sorted({cands[j][1] for j in js})
        ie, is_ = {k: i for i, k in enumerate(ends)}, {k: i for i, k in enumerate(starts)}
        C = np.full((len(ends), len(starts)), 1e6)
        for j in js: C[ie[cands[j][0]], is_[cands[j][1]]] = -np.log(max(p[j], 1e-9))
        for a, b in zip(*linear_sum_assignment(C)):
            if C[a, b] < 1e6: succ[ends[a]] = starts[b]
    has_pred = set(succ.values())
    for k in tracks:
        if k in has_pred: continue
        cur = k
        while cur in succ: joins.append((cur, succ[cur])); cur = succ[cur]; label[cur] = label[k]
    res = {t: [dict(r) for r in rows] for t, rows in results.items()}
    for k, obs in tracks.items():
        for o in obs: res[o[2]][o[3]]['tracking_id'] = label[k]
    return res, joins
def write(arm, res):
    (OUT/arm).mkdir(exist_ok=True); json.dump(dict(results=res, meta=META), open(OUT/arm/'tracking_result.json', 'w'))
def join_stats(joins, major, tracks):
    st = defaultdict(Counter)
    for a, b in joins:
        same = major[a] is not None and major[a] == major[b]
        st[a[1]]['joins'] += 1; st[a[1]]['same_object'] += same
        st[a[1]]['gap_boxes'] += tracks[b][0][0] - tracks[a][-1][0] - 1
    return {c: dict(v) for c, v in st.items()}

stats = {}
train_arms = ['TRAIN_HEUR'] + ['TRAIN_LEARN_t%g' % t for t in TAUS]
res, j = link(train_res, trk_tr, cand_tr, heur(X_tr), 0.5); write('TRAIN_HEUR', res); stats['TRAIN_HEUR'] = join_stats(j, maj_tr, trk_tr)
for t in TAUS:
    res, j = link(train_res, trk_tr, cand_tr, p_oof, t); write('TRAIN_LEARN_t%g' % t, res)
    stats['TRAIN_LEARN_t%g' % t] = join_stats(j, maj_tr, trk_tr)
run_evals([(a, 'train', 1) for a in ['TRAIN_BASE'] + train_arms], par=4)
M = {a: metrics(OUT/a/'train_I1') for a in ['TRAIN_BASE'] + train_arms}
for a in ['TRAIN_BASE'] + train_arms:
    print('TRAIN %-18s mean %.2f  ' % (a, 100*M[a]['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*M[a][c]['amota']) for c in CLASSES), flush=True)
tau = max(TAUS, key=lambda t: M['TRAIN_LEARN_t%g' % t]['mean']['amota'])
print('CHOSEN TAU (TRAIN32 mean AMOTA, out-of-fold)', tau, flush=True)

# ------------------------------------------------------------------ val, once
res, j = link(base_val['results'], trk_va, cand_va, p_va, tau); write('VAL_LEARN', res); stats['VAL_LEARN'] = join_stats(j, maj_va, trk_va)
res, j = link(base_val['results'], trk_va, cand_va, heur(X_va), 0.5); write('VAL_HEUR', res); stats['VAL_HEUR'] = join_stats(j, maj_va, trk_va)
(OUT/'VAL_BASE').mkdir(exist_ok=True)
json.dump(base_val, open(OUT/'VAL_BASE/tracking_result.json', 'w'))
run_evals([('VAL_LEARN', 'val', 1), ('VAL_HEUR', 'val', 1), ('VAL_BASE', 'val', 0), ('VAL_LEARN', 'val', 0)], par=3)
V = {'VAL_BASE_I1': metrics(REL)}
for a, i in (('VAL_BASE', 0), ('VAL_HEUR', 1), ('VAL_LEARN', 1), ('VAL_LEARN', 0)): V['%s_I%d' % (a, i)] = metrics(OUT/a/('val_I%d' % i))
b = V['VAL_BASE_I1']
for a, r in V.items():
    print('VAL %-14s mean %.2f (%+.2f)  ' % (a, 100*r['mean']['amota'], 100*(r['mean']['amota'] - b['mean']['amota'])) +
          ' '.join('%s %+.2f' % (c[:4], 100*(r[c]['amota'] - b[c]['amota'])) for c in CLASSES), flush=True)
print('JOINS', json.dumps({k: stats[k] for k in ('VAL_HEUR', 'VAL_LEARN')}), flush=True)
json.dump(dict(tau=tau, taus=TAUS, gmax=GMAX, dgate=DGATE, seed=SEED, features=FEATS, diag=diag, joins=stats,
               train=M, val=V), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
