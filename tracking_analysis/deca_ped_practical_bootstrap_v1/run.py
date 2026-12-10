"""Paired scene bootstrap of pedestrian AMOTA for the practical methods (paper draft Table 2; NOTES.md section 14).
Exact per-scene decomposition of the nuScenes devkit's AMOTA:
  * per scene: GT pedestrian count, the scores of matched predictions at no threshold (used by the devkit to set the
    40 recall thresholds), and (matches, misses, switches, FP) at every distinct track score in that scene;
  * a resample of scenes pools these with multiplicity, recomputes the 40 thresholds exactly as
    TrackingEvaluation.compute_thresholds does, sums the counts at each threshold, and computes MOTAR and AMOTA.
Validated by recomputing every method's full-val AMOTA (no resampling) against the official devkit run.
Two bootstraps, 10,000 resamples each, seed 20261204, paired across methods:
  FULL: all val scenes.  ODD: odd scenes only (held out from the even-scene selection/training).
Usage: run.py               -> whole experiment;   run.py extract ARM -> per-scene tables for one arm."""
import json, sys, subprocess
from pathlib import Path
import numpy as np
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
ROOT = _root(); OUT = _out('deca_ped_practical_bootstrap_v1')
DATA = str(ROOT/'PCP-MV/data/nuscenes')
ARMS = {'BASE': (ROOT/'deca_ped_tracking_ceiling_v1/BASE', 0.7946364779394062),
        'SWAP_REPAIR': (ROOT/'deca_ped_swap_repair_v1/L8_tau0.25', None),
        'LINKER': (ROOT/'deca_ped_fragment_linker_v1/G6_D1', None),
        'LEN_RESCORE': (ROOT/'deca_ped_track_rescore_v1/HEUR_k8', None),
        'LOGREG': (ROOT/'deca_ped_track_rescore_v1/LOGREG', None)}
OFFICIAL = {'BASE': ROOT/'deca_ped_tracking_ceiling_v1/BASE', 'SWAP_REPAIR': ROOT/'deca_ped_swap_repair_v1/L8_tau0.25',
            'LINKER': ROOT/'deca_ped_fragment_linker_v1/G6_D1/all', 'LEN_RESCORE': ROOT/'deca_ped_track_rescore_v1/HEUR_k8/all',
            'LOGREG': ROOT/'deca_ped_track_rescore_v1/LOGREG/all'}
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
scene_of, sid = {}, -1
for f in frames:
    if f['first']: sid += 1
    scene_of[f['token']] = sid

def extract(arm):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.tracking.algo import TrackingEvaluation
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    from nuscenes.eval.tracking.utils import create_motmetrics
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    (OUT/arm).mkdir(exist_ok=True)
    ev = TrackingEval(config=cfg, result_path=str(ARMS[arm][0]/'tracking_result.json'), eval_set='val',
                      output_dir=str(OUT/arm), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    mh = create_motmetrics()
    names = ['num_matches', 'num_misses', 'num_switches', 'num_false_positives']
    out = []
    for st in ev.tracks_gt:
        tg = {st: ev.tracks_gt[st]}; tp = {st: ev.tracks_pred.get(st, {t: [] for t in ev.tracks_gt[st]})}
        te = TrackingEvaluation(tg, tp, 'pedestrian', cfg.dist_fcn_callable, cfg.dist_th_tp, cfg.min_recall,
                                num_thresholds=TrackingMetricData.nelem, metric_worst=cfg.metric_worst, verbose=False,
                                output_dir=str(OUT/arm), render_classes=[])
        gtn = sum(1 for fr in tg[st].values() for b in fr if b.tracking_name == 'pedestrian')
        idx = None
        for fr in list(tg[st].values()) + list(tp[st].values()):
            for b in fr:
                if b.sample_token in scene_of: idx = scene_of[b.sample_token]; break
            if idx is not None: break
        _, scores = te.accumulate_threshold(None)
        u = sorted({b.tracking_score for fr in tp[st].values() for b in fr if b.tracking_name == 'pedestrian'}, reverse=True)
        counts = []
        for s in u:
            acc, _ = te.accumulate_threshold(s)
            summ = mh.compute(acc, metrics=names, name='x')
            counts.append([int(summ[n].iloc[0]) for n in names])
        out.append(dict(scene=idx, token=st, gt=gtn, scores=[float(x) for x in scores], u=u, counts=counts))
    json.dump(out, open(OUT/arm/'per_scene.json', 'w'))
    print('EXTRACTED', arm, len(out), flush=True)
if len(sys.argv) == 3 and sys.argv[1] == 'extract':
    extract(sys.argv[2]); sys.exit()

# ---- extraction, at most 4 at once (50 GB workspace limit)
todo = [a for a in ARMS if not (OUT/a/'per_scene.json').exists()]
live = []
for a in todo:
    (OUT/a).mkdir(exist_ok=True)
    live.append((a, subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'extract', a],
                                     stdout=open(OUT/a/'extract.log', 'w'), stderr=subprocess.STDOUT)))
    if len(live) == 4:
        a0, p0 = live.pop(0); assert p0.wait() == 0, 'extract failed ' + a0
for a0, p0 in live: assert p0.wait() == 0, 'extract failed ' + a0

L = 40; REC = np.linspace(0.1, 1, L).round(12)
def tables(arm):
    sc = json.load(open(OUT/arm/'per_scene.json'))
    sc = [s for s in sc if s['scene'] is not None]
    return {s['scene']: s for s in sc}
T = {a: tables(a) for a in ARMS}
scenes = sorted(set.intersection(*[set(t) for t in T.values()]))
print('SCENES', len(scenes), {a: len(t) for a, t in T.items()}, flush=True)

def prep(arm):
    """Per scene arrays: gt, scores, u (desc), counts (len(u) x 4)."""
    return [(T[arm][s]['gt'], np.array(T[arm][s]['scores']), -np.array(T[arm][s]['u']),
             np.array(T[arm][s]['counts'], dtype=float).reshape(-1, 4)) for s in scenes]
P = {a: prep(a) for a in ARMS}

def amota(arm, w):
    """w: multiplicity per scene (len(scenes)). Returns (amota, levels, quality)."""
    sel = [(k, int(c)) for k, c in enumerate(w) if c > 0]
    G = sum(P[arm][k][0]*c for k, c in sel)
    sc = np.concatenate([np.repeat(P[arm][k][1], c) for k, c in sel]) if sel else np.array([])
    if len(sc) == 0 or G == 0: return 0., 0, np.nan
    sc = np.sort(sc)[::-1]; rec = np.arange(1, len(sc)+1)/G
    thr = np.interp(REC, rec, sc, right=0); thr[REC > rec.max()] = np.nan
    ok = ~np.isnan(thr); th = thr[ok]
    tot = np.zeros((len(th), 4))
    for k, c in sel:
        g, _, negu, C = P[arm][k]
        j = np.searchsorted(negu, -th, side='right')      # number of distinct scores >= th
        cnt = np.zeros((len(th), 4)); has = j > 0
        cnt[has] = C[j[has]-1]; cnt[~has, 1] = g           # no predictions kept: every GT box is a miss
        tot += c*cnt
    m, miss, sw, fp = tot.T
    r = m/G; den = r*G
    with np.errstate(divide='ignore', invalid='ignore'):
        mo = np.where(den > 0, np.maximum(0, 1 - ((miss+sw+fp) - (1-r)*G)/den), 0.)
    return float(mo.sum()/L), int(ok.sum()), float(mo.mean()) if ok.any() else np.nan

# ---- validation against official devkit runs
val = {}
for a in ARMS:
    off = json.load(open(OFFICIAL[a]/'metrics_summary.json'))['label_metrics']['amota']['pedestrian']
    mine = amota(a, np.ones(len(scenes)))
    val[a] = dict(official=off, recomputed=mine[0], levels=mine[1], quality=mine[2])
    print('VALIDATE %-12s official %.4f recomputed %.4f levels %d quality %.4f' % (a, off, *mine), flush=True)
assert all(abs(v['official'] - v['recomputed']) < 2e-3 for v in val.values()), 'recomputation does not match devkit'

rng = np.random.default_rng(20261204); B = 10000
res = {}
for name, pool in (('FULL', np.arange(len(scenes))), ('ODD', np.array([k for k, s in enumerate(scenes) if s % 2 == 1]))):
    draws = {a: np.zeros((B, 3)) for a in ARMS}
    for b in range(B):
        w = np.zeros(len(scenes)); np.add.at(w, rng.choice(pool, size=len(pool), replace=True), 1)
        for a in ARMS: draws[a][b] = amota(a, w)
        if b % 1000 == 0: print(name, 'resample', b, flush=True)
    w = np.zeros(len(scenes)); w[pool] = 1
    pt = {a: amota(a, w) for a in ARMS}
    res[name] = {}
    for a in ARMS:
        if a == 'BASE': continue
        d = 100*(draws[a][:, 0] - draws['BASE'][:, 0]); dn = draws[a][:, 1] - draws['BASE'][:, 1]
        res[name][a] = dict(base=100*pt['BASE'][0], arm=100*pt[a][0], delta=100*(pt[a][0]-pt['BASE'][0]),
                            ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                            p_le_0=float(np.mean(d <= 0)), levels_delta_mean=float(dn.mean()),
                            levels_delta_dist={str(int(k)): int(v) for k, v in zip(*np.unique(dn, return_counts=True))})
        r = res[name][a]
        print('%-4s %-12s base %.2f arm %.2f delta %+.2f CI [%+.2f, %+.2f] p(<=0) %.4f  dlevels %s' %
              (name, a, r['base'], r['arm'], r['delta'], *r['ci95'], r['p_le_0'], r['levels_delta_dist']), flush=True)
json.dump(dict(validation=val, bootstrap=res, B=B, seed=20261204, scenes=len(scenes)), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
