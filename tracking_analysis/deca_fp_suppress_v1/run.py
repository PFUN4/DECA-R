"""Track-level false-positive suppression for truck and trailer with PCP-MV's own BEV features (NOTES.md GPU item 2).
The oracles (section 16) put the headroom here: removing false truck/trailer boxes is worth +10.9 / +15.8 AMOTA, and
ranking real tracks above false ones (ORACLE_RESCORE) +9.9 / +14.1.
Inputs: deca_fp_features_v1 (GPU feature pass): per sample, the detector's boxes with BEV features (train), and BEV
features at the released val detections (val).
Method (fixed in advance, nothing selected on val):
  * TRAIN: the released greedy tracker (max_age 3, pub_test.py's input filter and per-class range filter) is run on
    the re-run train detections of all 700 train scenes. A truck/trailer track is REAL if at least half its boxes are
    owned by a same-class ground-truth box within 2 m (Hungarian per frame), as in section 16.
  * Track features: STATS = length, mean/max/std score, mean ego distance, mean speed, mean size (w, l, h);
    FEAT = STATS + the track mean of the LiDAR (256) and neck (512) BEV features at its boxes.
  * One gradient-boosted classifier per class and feature set, trained on TRAIN tracks.
  * VAL: the released tracker output. Each truck/trailer track's tracking_score becomes the classifier's P(real)
    (pure re-scoring: no box is removed and no threshold is chosen). Other classes are unchanged.
Arms: BASE (released), STATS, FEAT, ORACLE (P = the ground-truth label; reference only).
Added after the first run showed train tracks are far cleaner than val (the detector was trained on train: 60% vs
20% real): STATS_CV, FEAT_CV = the same classifiers trained on val tracks with 4-fold cross-validation by scene
(fold = rank of the scene in a seeded permutation, mod 4), so every val track is scored by a model that never saw its
scene. Hyperparameters unchanged; nothing is tuned. Devkit AMOTA with
interpolation on (I1) and off (I0), paired scene bootstrap (10,000) via deca_gapfill_v2's exact per-scene AMOTA.
Usage: run.py [--root PATH];  run.py eval ARM SPLIT INTERP;  run.py extract NAME RESULT_JSON INTERP."""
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
ROOT = _root(); OUT = _out('deca_fp_suppress_v1')
import json, copy, subprocess, time, pickle
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'
FEATS = ROOT/'deca_fp_features_v1'; DETS_VAL = ROOT/'PCP-MV/eval_results/results_nusc.json'
V1, V2 = ROOT/'deca_gapfill_v1', ROOT/'deca_gapfill_v2'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
TARGET = ['truck', 'trailer']
DET_CLS = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
CLASS_RANGE = dict(car=50, truck=50, bus=50, trailer=50, construction_vehicle=50, pedestrian=40, motorcycle=40,
                   bicycle=40, traffic_cone=30, barrier=30)       # nuScenes detection config, as in the released file
B, BOOT_SEED, MODEL_SEED = 10000, 20261218, 20261218

_v1 = (V1/'run.py').read_text(); _v2 = (V2/'run.py').read_text()
exec(_v1[_v1.index('def evaluate(arm, split, interp):'):_v1.index("if len(sys.argv) == 5 and sys.argv[1] == 'eval':")])
exec(_v2[_v2.index('def extract(name, path, interp):'):_v2.index("if len(sys.argv) == 5 and sys.argv[1] == 'extract':")])
if len(sys.argv) == 5 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()
if len(sys.argv) == 5 and sys.argv[1] == 'extract':
    extract(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()

from pyquaternion import Quaternion
sys.path.insert(0, str(ROOT/'PCP-MV/tools/nusc_tracking'))
from pub_tracker import PubTracker
KEYS = ('sample_token', 'translation', 'size', 'rotation', 'velocity', 'detection_name', 'detection_score')
def score_filter(rows):            # the released driver's input filter
    return [r for r in rows if (r['detection_name'] == 'pedestrian' and r['detection_score'] > 0.1) or
            (r['detection_name'] != 'pedestrian' and r['detection_score'] > 0.025)]
def frames_from_infos(infos):
    """Scene sequences from the info prev links: [(token, scene_idx, frame_idx, t_seconds)]."""
    by = {i['token']: i for i in infos}; nxt = {i['prev']: i['token'] for i in infos if i['prev'] in by}
    out = []
    for si, first in enumerate(sorted([i for i in infos if i['prev'] not in by], key=lambda i: i['timestamp'])):
        t, fi = first['token'], 0
        while t is not None:
            out.append((t, si, fi, by[t]['timestamp']*1e-6)); fi += 1; t = nxt.get(t)
    assert len(out) == len(infos); return out
def poses(inf):
    return (Quaternion(inf['lidar2ego_rotation']).rotation_matrix, np.array(inf['lidar2ego_translation']),
            Quaternion(inf['ego2global_rotation']).rotation_matrix, np.array(inf['ego2global_translation']))
def run_pub(frames, dets):
    res = {}
    for tok, _, fi, ts in frames:
        if fi == 0: tr = PubTracker(max_age=3, hungarian=False); tr.reset(); last = ts
        lag = ts - last; last = ts
        rows = score_filter([{k: copy.deepcopy(r[k]) for k in KEYS} for r in dets[tok]])
        res[tok] = [dict(sample_token=tok, translation=r['translation'], size=r['size'], rotation=r['rotation'],
                         velocity=r['velocity'], tracking_id=str(r['tracking_id']), tracking_name=r['detection_name'],
                         tracking_score=r['detection_score']) for r in tr.step_centertrack(rows, lag)
                    if r['active'] and r['detection_name'] in CLASSES]
    return res
def gt_global(inf):
    R1, t1, R2, t2 = poses(inf); m = inf['valid_flag']
    xyz = (inf['gt_boxes'][m, :3] @ R1.T + t1) @ R2.T + t2
    return xyz, inf['gt_names'][m]
def track_table(res, frames, infos, scene_of, look):
    """Truck/trailer tracks of a tracking result -> {key: [box rows]} with features and ground-truth ownership."""
    tr = defaultdict(list)
    for tok, *_ in frames:
        inf = infos[tok]; gx, gn = gt_global(inf); R1, t1, R2, t2 = poses(inf)
        for c in TARGET:
            idx = [k for k, r in enumerate(res[tok]) if r['tracking_name'] == c]
            if not idx: continue
            P = np.array([res[tok][k]['translation'] for k in idx]); G = gx[gn == c]
            own = np.zeros(len(idx), bool)
            if len(G):
                D = np.linalg.norm(P[:, None, :2] - G[None, :, :2], axis=2); a, b = linear_sum_assignment(D)
                own[a[D[a, b] <= 2.0]] = True
            ego = (P - t2) @ R2
            for j, k in enumerate(idx):
                r = res[tok][k]; f = look[tok][key_xy(r['translation'])]
                tr[(scene_of[tok], c, r['tracking_id'])].append(dict(
                    score=r['tracking_score'], dist=float(np.linalg.norm(ego[j, :2])), speed=float(np.linalg.norm(r['velocity'][:2])),
                    size=r['size'], own=bool(own[j]), fl=f[0], fn=f[1], tok=tok, k=k))
    return tr
def key_xy(t): return (round(float(t[0]), 4), round(float(t[1]), 4), str(round(float(t[2]), 4)))
def featurise(boxes, use_feat):
    s = np.array([b['score'] for b in boxes]); sz = np.array([b['size'] for b in boxes])
    v = [len(boxes), s.mean(), s.max(), s.std(), np.mean([b['dist'] for b in boxes]), np.mean([b['speed'] for b in boxes]), *sz.mean(0)]
    if use_feat:
        v += list(np.mean([b['fl'] for b in boxes], 0, dtype=np.float32)) + list(np.mean([b['fn'] for b in boxes], 0, dtype=np.float32))
    return np.array(v, np.float32)
def write(arm, res, meta):          # devkit limit: <= 500 boxes per sample
    res = {t: sorted(rows, key=lambda r: -r['tracking_score'])[:500] if len(rows) > 500 else rows for t, rows in res.items()}
    (OUT/arm).mkdir(exist_ok=True); json.dump(dict(results=res, meta=meta), open(OUT/arm/'tracking_result.json', 'w'))
def metrics(d):
    s = json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']
    out = {c: dict(amota=s['amota'][c], ids=s['ids'][c], fp=s['fp'][c], fn=s['fn'][c]) for c in CLASSES}
    out['mean'] = dict(amota=float(np.mean([out[c]['amota'] for c in CLASSES]))); return out
def run_jobs(jobs, par):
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

# ------------------------------------------------------------------ 1. TRAIN: re-run detections, released tracker, labelled tracks
TI = pickle.load(open(Path(DATA)/'nuscenes_infos_train.pkl', 'rb'))['infos']; TINF = {i['token']: i for i in TI}
tframes = frames_from_infos(TI); tscene = {t: s for t, s, *_ in tframes}
missing = [t for t, *_ in tframes if not (FEATS/'train'/(t + '.npz')).exists()]
assert not missing, 'feature pass incomplete for train: %d samples missing' % len(missing)
tdets, tlook = {}, {}
for tok, *_ in tframes:
    z = dict(np.load(FEATS/'train'/(tok + '.npz'))); inf = TINF[tok]; R1, t1, R2, t2 = poses(inf)
    b = z['boxes'].astype(np.float64); ego = b[:, :3] @ R1.T + t1; g = ego @ R2.T + t2
    vel = np.c_[b[:, 7:9], np.zeros(len(b))] @ (R2 @ R1).T; q0 = Quaternion(matrix=R2 @ R1)
    rows, lk = [], {}
    for k in range(len(b)):
        name = DET_CLS[int(z['labels'][k])]
        if name not in TARGET: continue     # the tracker gates matches by class, so truck/trailer tracks are unchanged
        if np.linalg.norm(ego[k, :2]) > CLASS_RANGE[name]: continue
        rows.append(dict(sample_token=tok, translation=g[k].tolist(), size=b[k, 3:6].tolist(),
                         rotation=list(q0*Quaternion(axis=[0, 0, 1], radians=float(b[k, 6]))),
                         velocity=vel[k, :2].tolist(), detection_name=name, detection_score=float(z['scores'][k])))
        lk[key_xy(g[k])] = (z['feat_lidar'][k].copy(), z['feat_neck'][k].copy())   # copies: a view would keep the whole array
    tdets[tok] = rows; tlook[tok] = lk
tres = run_pub(tframes, tdets); del tdets
TT = track_table(tres, tframes, TINF, tscene, tlook); del tres, tlook
print('TRAIN tracks: ' + ', '.join('%s %d (real %.1f%%)' % (c, sum(k[1] == c for k in TT), 100*np.mean([np.mean([b['own'] for b in v]) >= 0.5 for k, v in TT.items() if k[1] == c])) for c in TARGET), flush=True)

# ------------------------------------------------------------------ 2. VAL: released tracks with features at the released detections
VI = pickle.load(open(Path(DATA)/'nuscenes_infos_val.pkl', 'rb'))['infos']; VINF = {i['token']: i for i in VI}
val_frames, si = [], -1
for f in json.load(open(REL/'frames_meta.json'))['frames']:
    if f['first']: si += 1; fi = 0
    val_frames.append((f['token'], si, fi, f['timestamp'])); fi += 1
vscene = {t: s for t, s, *_ in val_frames}
RD = json.load(open(DETS_VAL))['results']; vlook = {}
for tok, *_ in val_frames:
    z = dict(np.load(FEATS/'val'/(tok + '.npz'))); rel = RD[tok]
    assert len(rel) == len(z['rel_feat_lidar'])
    vlook[tok] = {key_xy(r['translation']): (z['rel_feat_lidar'][i].copy(), z['rel_feat_neck'][i].copy()) for i, r in enumerate(rel) if r['detection_name'] in TARGET}
del RD
base = json.load(open(REL/'tracking_result.json')); META = base['meta']; base = base['results']
VT = track_table(base, val_frames, VINF, vscene, vlook); del vlook
print('VAL tracks: ' + ', '.join('%s %d (real %.1f%%)' % (c, sum(k[1] == c for k in VT), 100*np.mean([np.mean([b['own'] for b in v]) >= 0.5 for k, v in VT.items() if k[1] == c])) for c in TARGET), flush=True)

# ------------------------------------------------------------------ 3. classifiers (train only) and re-scored val arms
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
P, clf_stats = {}, {}
for c in TARGET:
    tk = [k for k in TT if k[1] == c]; vk = [k for k in VT if k[1] == c]
    ytr = np.array([np.mean([b['own'] for b in TT[k]]) >= 0.5 for k in tk]); yva = np.array([np.mean([b['own'] for b in VT[k]]) >= 0.5 for k in vk])
    P['ORACLE', c] = dict(zip(vk, yva.astype(float)))
    for arm, use in (('STATS', False), ('FEAT', True)):
        Xtr = np.stack([featurise(TT[k], use) for k in tk]); Xva = np.stack([featurise(VT[k], use) for k in vk])
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=MODEL_SEED).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]; P[arm, c] = dict(zip(vk, p))
        base_auc = roc_auc_score(yva, [np.mean([b['score'] for b in VT[k]]) for k in vk])
        clf_stats['%s|%s' % (arm, c)] = dict(train_tracks=len(tk), train_real=float(ytr.mean()), val_tracks=len(vk), val_real=float(yva.mean()),
                                             auc=float(roc_auc_score(yva, p)), ap=float(average_precision_score(yva, p)), auc_mean_score=float(base_auc))
        print('CLF %-6s %-8s val AUC %.3f AP %.3f (mean detection score AUC %.3f)' % (arm, c, clf_stats['%s|%s' % (arm, c)]['auc'],
                                                                                    clf_stats['%s|%s' % (arm, c)]['ap'], base_auc), flush=True)
for c in TARGET:                                   # 4-fold cross-validation by val scene
    vk = [k for k in VT if k[1] == c]; yva = np.array([np.mean([b['own'] for b in VT[k]]) >= 0.5 for k in vk])
    perm = np.random.default_rng(MODEL_SEED).permutation(sorted(set(vscene.values())))
    fold_of = {sc: r % 4 for r, sc in enumerate(perm)}; fold = np.array([fold_of[k[0]] for k in vk])
    for arm, use in (('STATS_CV', False), ('FEAT_CV', True)):
        X = np.stack([featurise(VT[k], use) for k in vk]); p = np.zeros(len(vk))
        for f in range(4):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=MODEL_SEED).fit(X[fold != f], yva[fold != f])
            p[fold == f] = m.predict_proba(X[fold == f])[:, 1]
        P[arm, c] = dict(zip(vk, p))
        clf_stats['%s|%s' % (arm, c)] = dict(val_tracks=len(vk), val_real=float(yva.mean()), auc=float(roc_auc_score(yva, p)),
                                             ap=float(average_precision_score(yva, p)))
        print('CLF %-8s %-8s val AUC %.3f AP %.3f (out-of-fold)' % (arm, c, clf_stats['%s|%s' % (arm, c)]['auc'], clf_stats['%s|%s' % (arm, c)]['ap']), flush=True)
ARMS = ('BASE', 'STATS', 'FEAT', 'ORACLE', 'STATS_CV', 'FEAT_CV')
for arm in ARMS:
    if (OUT/arm/'tracking_result.json').exists(): continue
    res = {t: [dict(r) for r in rows] for t, rows in base.items()}
    if arm != 'BASE':
        for tok, rows in res.items():
            for r in rows:
                if r['tracking_name'] in TARGET:
                    r['tracking_score'] = float(P[arm, r['tracking_name']][(vscene[tok], r['tracking_name'], r['tracking_id'])])
    write(arm, res, META)

# ------------------------------------------------------------------ 4. official evaluations, per-scene tables, bootstrap
BOOT = {'%s_I%d' % (a, i): (OUT/a/'tracking_result.json', i, OUT/a/('val_I%d' % i)) for a in ARMS for i in (1, 0)}
jobs = []
for a in ARMS:
    for i in (1, 0):
        d = OUT/a/('val_I%d' % i); n = '%s_I%d' % (a, i)
        jobs.append(('eval %s I%d' % (a, i), ['eval', a, 'val', str(i)], d/'eval.log', d/'metrics_summary.json'))
        jobs.append(('extract ' + n, ['extract', n, str(OUT/a/'tracking_result.json'), str(i)], OUT/'boot'/n/'extract.log', OUT/'boot'/n/'per_scene.json'))
run_jobs(jobs, par=1)    # runs beside the 3DMOTFormer analysis; keeps memory under the 50 GB limit
V = {n: metrics(d) for n, (_, _, d) in BOOT.items()}
for n, r in V.items():
    print('VAL %-10s mean %.2f  ' % (n, 100*r['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*r[c]['amota']) for c in CLASSES), flush=True)
L = 40; REC = np.linspace(0.1, 1, L).round(12)
TB = {}
for a in BOOT:
    sc = json.load(open(OUT/'boot'/a/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in BOOT for c in CLASSES])); K = len(scenes)
exec(_v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')])
PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}
for a, (_, _, d) in BOOT.items():
    off = json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']['amota']
    dm = max(abs(off[c] - amota_vec(PP[a, c], np.ones(K))[0]) for c in CLASSES)
    print('VALIDATE %-10s max |official - recomputed| %.2e' % (a, dm), flush=True); assert dm < 2e-3
rng = np.random.default_rng(BOOT_SEED)
draws = {a: np.zeros((B, len(CLASSES))) for a in BOOT}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in BOOT:
        for k, c in enumerate(CLASSES): draws[a][b, k] = amota_vec(PP[a, c], w)[0]
point = {a: np.array([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in BOOT}
COMP = [('STATS_I1', 'BASE_I1'), ('FEAT_I1', 'BASE_I1'), ('FEAT_I1', 'STATS_I1'), ('ORACLE_I1', 'BASE_I1'),
        ('STATS_I0', 'BASE_I0'), ('FEAT_I0', 'BASE_I0'), ('FEAT_I0', 'STATS_I0'),
        ('STATS_CV_I1', 'BASE_I1'), ('FEAT_CV_I1', 'BASE_I1'), ('FEAT_CV_I1', 'STATS_CV_I1'),
        ('STATS_CV_I0', 'BASE_I0'), ('FEAT_CV_I0', 'BASE_I0'), ('FEAT_CV_I0', 'STATS_CV_I0')]
boot = {}
for a, b0 in COMP:
    key = '%s - %s' % (a, b0); r = {}
    for k, c in enumerate(CLASSES + ['mean']):
        if c == 'mean': d = 100*(draws[a].mean(1) - draws[b0].mean(1)); pt = 100*(point[a].mean() - point[b0].mean())
        else: d = 100*(draws[a][:, k] - draws[b0][:, k]); pt = 100*(point[a][k] - point[b0][k])
        r[c] = dict(delta=float(pt), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le_0=float(np.mean(d <= 0)))
    boot[key] = r; m = r['mean']
    print('BOOT %-22s mean %+.2f [%+.2f, %+.2f] p(<=0) %.4f | truck %+.2f [%+.2f, %+.2f]  trailer %+.2f [%+.2f, %+.2f]' % (
        key, m['delta'], *m['ci95'], m['p_le_0'], r['truck']['delta'], *r['truck']['ci95'], r['trailer']['delta'], *r['trailer']['ci95']), flush=True)
json.dump(dict(classifiers=clf_stats, val=V, point={a: dict(zip(CLASSES, map(float, v)), mean=float(v.mean())) for a, v in point.items()},
               bootstrap=boot, B=B, seed=BOOT_SEED, model_seed=MODEL_SEED, scenes=K), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
