"""Step 3b of the publication plan (NOTES.md section 18): a wider threshold grid on train, and a paired scene bootstrap
on val, for the learned gap-filling linker of deca_gapfill_v1 (section 17).
Lines up to "step 3b" are deca_gapfill_v1 unchanged (data, candidates, model, linking). The run then:
  * checks that it reproduces v1's linked tracks exactly (train and val, TAU 0.2);
  * evaluates TAU in TAUS_NEW on TRAIN32 (official devkit), reuses v1's evaluations for v1's grid, and picks TAU by
    mean-of-7 AMOTA on TRAIN32 over the union. v1 picked the lowest value of its grid (0.2), hence the extension;
  * if the pick is not 0.2, runs the learned linker once on val with it (prediction interpolation on and off);
  * runs a paired scene bootstrap over the 150 val scenes (10,000 resamples) of mean-of-7 and per-class AMOTA, using an
    exact per-scene decomposition of the devkit's AMOTA (section 14, extended to all classes and vectorised). This is
    validated against the official runs and against section 14's loop form.
Usage: run.py [--root PATH] -> whole experiment;  run.py eval ARM SPLIT INTERP;  run.py extract NAME RESULT_JSON INTERP."""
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
ROOT = _root(); OUT = _out('deca_gapfill_v2')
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

def extract(name, path, interp):
    """Per-scene tables for the bootstrap, every class: GT count, matched scores at no threshold, and
    (matches, misses, switches, FP) at every distinct track score in the scene."""
    import nuscenes.eval.tracking.evaluate as E
    import nuscenes.eval.tracking.loaders as TL
    from nuscenes.eval.tracking.algo import TrackingEvaluation
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    from nuscenes.eval.tracking.utils import create_motmetrics
    from nuscenes.eval.common.config import config_factory
    if not interp:
        orig = TL.create_tracks
        def create_tracks(all_boxes, nusc, eval_split, gt):
            if gt: return orig(all_boxes, nusc, eval_split, gt)
            keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t
            try: return orig(all_boxes, nusc, eval_split, gt)
            finally: TL.interpolate_tracks = keep
        E.create_tracks = create_tracks
    cfg = config_factory('tracking_nips_2019'); d = OUT/'boot'/name; d.mkdir(parents=True, exist_ok=True)
    ev = E.TrackingEval(config=cfg, result_path=path, eval_set='val', output_dir=str(d), verbose=False,
                        nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    mh = create_motmetrics(); names = ['num_matches', 'num_misses', 'num_switches', 'num_false_positives']
    out = {}
    for c in CLASSES:
        out[c] = []
        for st in ev.tracks_gt:
            tg = {st: ev.tracks_gt[st]}; tp = {st: ev.tracks_pred.get(st, {t: [] for t in ev.tracks_gt[st]})}
            te = TrackingEvaluation(tg, tp, c, cfg.dist_fcn_callable, cfg.dist_th_tp, cfg.min_recall,
                                    num_thresholds=TrackingMetricData.nelem, metric_worst=cfg.metric_worst,
                                    verbose=False, output_dir=str(d), render_classes=[])
            gtn = sum(1 for fr in tg[st].values() for b in fr if b.tracking_name == c)
            _, scores = te.accumulate_threshold(None)
            u = sorted({b.tracking_score for fr in tp[st].values() for b in fr if b.tracking_name == c}, reverse=True)
            counts = []
            for s in u:
                acc, _ = te.accumulate_threshold(s)
                summ = mh.compute(acc, metrics=names, name='x')
                counts.append([int(summ[n].iloc[0]) for n in names])
            out[c].append(dict(token=st, gt=gtn, scores=[float(x) for x in scores], u=[float(x) for x in u], counts=counts))
        print('EXTRACTED', name, c, flush=True)
    json.dump(out, open(d/'per_scene.json', 'w'))
if len(sys.argv) == 5 and sys.argv[1] == 'extract':
    extract(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()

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

# ================================================================== step 3b (new in v2)
import time
V1 = ROOT/'deca_gapfill_v1'
TAUS_NEW = (0.02, 0.05, 0.08, 0.1, 0.13, 0.16)
TAUS_ALL = tuple(sorted(TAUS_NEW + TAUS))
B, BOOT_SEED = 10000, 20261211

def same(res, path):
    return json.loads(json.dumps(res)) == json.load(open(path))['results']
res, _ = link(train_res, trk_tr, cand_tr, p_oof, 0.2)
assert same(res, V1/'TRAIN_LEARN_t0.2/tracking_result.json'), 'does not reproduce v1 (train, TAU 0.2)'
res, _ = link(base_val['results'], trk_va, cand_va, p_va, 0.2)
assert same(res, V1/'VAL_LEARN/tracking_result.json'), 'does not reproduce v1 (val, TAU 0.2)'
del res
print('REPRODUCES v1 linked tracks (train and val, TAU 0.2)', flush=True)

# ------------------------------------------------------------------ wider TAU grid on TRAIN32
stats = json.load(open(V1/'summary.json'))['joins']
for t in TAUS_NEW:
    a = 'TRAIN_LEARN_t%g' % t
    res, j = link(train_res, trk_tr, cand_tr, p_oof, t); write(a, res); stats[a] = join_stats(j, maj_tr, trk_tr)
run_evals([('TRAIN_LEARN_t%g' % t, 'train', 1) for t in TAUS_NEW], par=4)
M = {a: metrics(V1/a/'train_I1') for a in ['TRAIN_BASE', 'TRAIN_HEUR'] + ['TRAIN_LEARN_t%g' % t for t in TAUS]}
M.update({'TRAIN_LEARN_t%g' % t: metrics(OUT/('TRAIN_LEARN_t%g' % t)/'train_I1') for t in TAUS_NEW})
def jsum(a):
    v = stats.get(a, {}); n = sum(x['joins'] for x in v.values()); k = sum(x['same_object'] for x in v.values())
    return n, k
for a in ['TRAIN_BASE', 'TRAIN_HEUR'] + ['TRAIN_LEARN_t%g' % t for t in TAUS_ALL]:
    n, k = jsum(a)
    print('TRAIN %-18s mean %.2f  joins %4d correct %4d  ' % (a, 100*M[a]['mean']['amota'], n, k) +
          ' '.join('%s %.2f' % (c[:4], 100*M[a][c]['amota']) for c in CLASSES), flush=True)
tau = max(TAUS_ALL, key=lambda t: M['TRAIN_LEARN_t%g' % t]['mean']['amota'])
print('CHOSEN TAU (TRAIN32 mean AMOTA over %s)' % (TAUS_ALL,), tau, flush=True)

# ------------------------------------------------------------------ val arms and bootstrap tables
NEW = tau != 0.2
if NEW:
    res, j = link(base_val['results'], trk_va, cand_va, p_va, tau); write('VAL_LEARN_SEL', res)
    stats['VAL_LEARN_SEL'] = join_stats(j, maj_va, trk_va); del res
BOOT = {'BASE_I1': (REL/'tracking_result.json', 1, REL),
        'HEUR_I1': (V1/'VAL_HEUR/tracking_result.json', 1, V1/'VAL_HEUR/val_I1'),
        'LEARN20_I1': (V1/'VAL_LEARN/tracking_result.json', 1, V1/'VAL_LEARN/val_I1'),
        'BASE_I0': (REL/'tracking_result.json', 0, V1/'VAL_BASE/val_I0'),
        'LEARN20_I0': (V1/'VAL_LEARN/tracking_result.json', 0, V1/'VAL_LEARN/val_I0')}
if NEW:
    BOOT['LEARNSEL_I1'] = (OUT/'VAL_LEARN_SEL/tracking_result.json', 1, OUT/'VAL_LEARN_SEL/val_I1')
    BOOT['LEARNSEL_I0'] = (OUT/'VAL_LEARN_SEL/tracking_result.json', 0, OUT/'VAL_LEARN_SEL/val_I0')

def run_jobs(jobs, par):
    """jobs: (name, argv, log, done_file), longest first; skips finished ones (resume); polls, so a slot refills at once."""
    pending, live, bad = [j for j in jobs if not Path(j[3]).exists()], [], {}
    while pending or live:
        while pending and len(live) < par:
            n, argv, log, _ = pending.pop(0); Path(log).parent.mkdir(parents=True, exist_ok=True)
            live.append((n, subprocess.Popen(['nice', '-n', '19', sys.executable, __file__] + argv,
                                             stdout=open(log, 'w'), stderr=subprocess.STDOUT)))
        time.sleep(10)
        for n, p in list(live):
            if p.poll() is not None:
                live.remove((n, p)); print('JOB', n, 'exit', p.returncode, flush=True)
                if p.returncode: bad[n] = p.returncode
    assert not bad, 'jobs failed: %s' % bad
jobs = []
if NEW:
    for i in (1, 0):
        d = OUT/'VAL_LEARN_SEL'/('val_I%d' % i)
        jobs.append(('eval VAL_LEARN_SEL I%d' % i, ['eval', 'VAL_LEARN_SEL', 'val', str(i)], d/'eval.log', d/'metrics_summary.json'))
for n, (path, i, _) in BOOT.items():
    d = OUT/'boot'/n
    jobs.append(('extract ' + n, ['extract', n, str(path), str(i)], d/'extract.log', d/'per_scene.json'))
run_jobs(jobs, par=3)

# ------------------------------------------------------------------ exact AMOTA from per-scene tables, vectorised
L = 40; REC = np.linspace(0.1, 1, L).round(12)
TB = {}
for a in BOOT:
    sc = json.load(open(OUT/'boot'/a/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in BOOT for c in CLASSES])); K = len(scenes)
print('SCENES', K, flush=True)
def prep(a, c):
    rows = [TB[a][c][s] for s in scenes]
    g = np.array([r['gt'] for r in rows], float)
    ms = np.concatenate([np.array(r['scores'], float) for r in rows] + [np.zeros(0)])
    msid = np.concatenate([np.full(len(r['scores']), k) for k, r in enumerate(rows)] + [np.zeros(0, int)]).astype(int)
    o = np.argsort(-ms, kind='stable'); U, D, usid = [], [], []
    for k, r in enumerate(rows):
        C = np.array(r['counts'], float).reshape(-1, 4)
        if not len(C): continue
        prev = np.vstack([[0, g[k], 0, 0], C[:-1]])
        U.append(np.array(r['u'], float)); D.append(C - prev); usid.append(np.full(len(C), k))
    U = np.concatenate(U) if U else np.zeros(0); D = np.vstack(D) if D else np.zeros((0, 4))
    usid = np.concatenate(usid).astype(int) if usid else np.zeros(0, int)
    ou = np.argsort(-U, kind='stable')
    loop = [(g[k], np.array(r['scores'], float), -np.array(r['u'], float), np.array(r['counts'], float).reshape(-1, 4))
            for k, r in enumerate(rows)]
    return dict(g=g, ms=ms[o], msid=msid[o], negU=-U[ou], D=D[ou], usid=usid[ou], loop=loop)
def motar(tot, G, ok):
    m, miss, sw, fp = tot.T; r = m/G; den = r*G
    with np.errstate(divide='ignore', invalid='ignore'):
        mo = np.where(den > 0, np.maximum(0, 1 - ((miss + sw + fp) - (1 - r)*G)/den), 0.)
    return float(mo.sum()/L), int(ok.sum()), float(mo.mean()) if ok.any() else np.nan
def amota_vec(P, w):
    G = float(w @ P['g']); wt = w[P['msid']]; keep = wt > 0
    if G == 0 or not keep.any(): return 0., 0, np.nan
    s, wt = P['ms'][keep], wt[keep]; cum = np.cumsum(wt)
    xp = np.empty(2*len(s)); xp[0::2] = (cum - wt + 1)/G; xp[1::2] = cum/G
    thr = np.interp(REC, xp, np.repeat(s, 2), right=0); thr[REC > cum[-1]/G] = np.nan
    ok = ~np.isnan(thr); th = thr[ok]
    cc = np.vstack([np.zeros(4), np.cumsum(P['D']*w[P['usid']][:, None], 0)])
    tot = cc[np.searchsorted(P['negU'], -th, side='right')] + np.array([0, G, 0, 0])
    return motar(tot, G, ok)
def amota_loop(P, w):                     # section 14's form, kept as a cross-check
    sel = [(k, int(c)) for k, c in enumerate(w) if c > 0]
    G = sum(P['loop'][k][0]*c for k, c in sel)
    sc = np.concatenate([np.repeat(P['loop'][k][1], c) for k, c in sel]) if sel else np.array([])
    if len(sc) == 0 or G == 0: return 0., 0, np.nan
    sc = np.sort(sc)[::-1]; rec = np.arange(1, len(sc) + 1)/G
    thr = np.interp(REC, rec, sc, right=0); thr[REC > rec.max()] = np.nan
    ok = ~np.isnan(thr); th = thr[ok]; tot = np.zeros((len(th), 4))
    for k, c in sel:
        g, _, negu, C = P['loop'][k]; j = np.searchsorted(negu, -th, side='right')
        cnt = np.zeros((len(th), 4)); has = j > 0; cnt[has] = C[j[has] - 1]; cnt[~has, 1] = g; tot += c*cnt
    return motar(tot, G, ok)
PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}

# validation: official devkit, and loop form on random resamples
val, worst_loop = {}, 0.
rng = np.random.default_rng(BOOT_SEED + 1)
checks = [np.bincount(rng.integers(0, K, K), minlength=K).astype(float) for _ in range(10)]
for a, (_, _, off_dir) in BOOT.items():
    off = json.load(open(Path(off_dir)/'metrics_summary.json'))['label_metrics']['amota']
    val[a] = {}
    for c in CLASSES:
        mine = amota_vec(PP[a, c], np.ones(K)); val[a][c] = dict(official=off[c], recomputed=mine[0], levels=mine[1])
        for w in checks: worst_loop = max(worst_loop, abs(amota_vec(PP[a, c], w)[0] - amota_loop(PP[a, c], w)[0]))
    dmax = max(abs(v['official'] - v['recomputed']) for v in val[a].values())
    print('VALIDATE %-12s max |official - recomputed| over classes %.2e' % (a, dmax), flush=True)
print('VALIDATE vectorised vs loop form, max difference %.2e' % worst_loop, flush=True)
assert all(abs(v['official'] - v['recomputed']) < 2e-3 for x in val.values() for v in x.values()), 'recomputation != devkit'
assert worst_loop < 1e-9, 'vectorised form != loop form'

# ------------------------------------------------------------------ paired scene bootstrap
rng = np.random.default_rng(BOOT_SEED)
draws = {a: np.zeros((B, len(CLASSES))) for a in BOOT}; lev = {a: np.zeros((B, len(CLASSES))) for a in BOOT}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in BOOT:
        for k, c in enumerate(CLASSES): draws[a][b, k], lev[a][b, k], _ = amota_vec(PP[a, c], w)
    if b % 1000 == 0: print('resample', b, flush=True)
point = {a: np.array([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in BOOT}
COMP = [('HEUR_I1', 'BASE_I1'), ('LEARN20_I1', 'BASE_I1'), ('LEARN20_I1', 'HEUR_I1'), ('LEARN20_I0', 'BASE_I0')]
if NEW: COMP += [('LEARNSEL_I1', 'BASE_I1'), ('LEARNSEL_I1', 'HEUR_I1'), ('LEARNSEL_I1', 'LEARN20_I1'), ('LEARNSEL_I0', 'BASE_I0')]
def ci(d): return dict(delta=None, ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                       p_le_0=float(np.mean(d <= 0)), p_ge_0=float(np.mean(d >= 0)))
boot = {}
for a, b0 in COMP:
    key = '%s - %s' % (a, b0); r = {}
    for ci_, c in enumerate(CLASSES + ['mean']):
        if c == 'mean': d = 100*(draws[a].mean(1) - draws[b0].mean(1)); pt = 100*(point[a].mean() - point[b0].mean())
        else: d = 100*(draws[a][:, ci_] - draws[b0][:, ci_]); pt = 100*(point[a][ci_] - point[b0][ci_])
        r[c] = ci(d); r[c]['delta'] = float(pt)
    r['levels_delta_mean'] = {c: float((lev[a][:, i] - lev[b0][:, i]).mean()) for i, c in enumerate(CLASSES)}
    boot[key] = r
    m = r['mean']
    print('BOOT %-26s mean %+.2f [%+.2f, %+.2f] p(<=0) %.4f p(>=0) %.4f | ' % (key, m['delta'], *m['ci95'], m['p_le_0'], m['p_ge_0']) +
          ' '.join('%s %+.2f [%+.2f,%+.2f]' % (c[:4], r[c]['delta'], *r[c]['ci95']) for c in CLASSES), flush=True)
V = {}
if NEW:
    for i in (1, 0): V['VAL_LEARN_SEL_I%d' % i] = metrics(OUT/'VAL_LEARN_SEL'/('val_I%d' % i))
json.dump(dict(tau=tau, taus=TAUS_ALL, taus_new=TAUS_NEW, B=B, seed=BOOT_SEED, scenes=K,
               train={a: M[a] for a in M}, joins=stats, val_new=V, validation=val, max_loop_diff=worst_loop,
               point={a: dict(zip(CLASSES, map(float, v)), mean=float(v.mean())) for a, v in point.items()}, bootstrap=boot),
          open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
