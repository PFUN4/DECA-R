"""Rank reversals under evaluator gap-filling (leaderboard re-scoring, Step 0; DECA-R/report/drafts/leaderboard_rescoring_scope.md).
PRE-REGISTERED (this file committed before its first run). For each detector and each unordered pair of trackers at their
authors' settings (no linker arms):
  D_on  = AMOTA_i - AMOTA_j with devkit interpolation on (I1, official);  D_off = the same with it off (I0, predictions only).
  Paired scene bootstrap, B = 10,000, one scene-weight draw shared by every arm of a detector (seed 20261217).
  Reversal: sign(D_on) != sign(D_off) at the point estimate.
  Significant reversal: the 95% percentile intervals of D_on and D_off both exclude 0 with opposite signs, and the pair
  survives Holm (alpha 0.05) on p_pair = max(p_on, p_off), p two-sided from the bootstrap, over all pairs of all detectors run.
  Secondary: Kendall tau between on and off rankings per detector with a bootstrap 95% interval.
Inputs are the existing per-scene tables (devkit replay, as every driver); each arm is validated against its official
metrics_summary.json (|official - recomputed| < 2e-3 per class) before use. Usage: python run.py [det ...] (default: lidar)."""
import json, sys, itertools
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); OUT = F/'deca_rank_reversal_v1'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
B, SEED, L = 10000, 20261217, 40; REC = np.linspace(0.1, 1, L).round(12)
REL = F/'PCP-MV/tools/nusc_tracking/res'
def arm(boot, val): return {i: (Path(str(boot) % i), Path(str(val) % i)) for i in (1, 0)}
SD, ST2, FP, MF, PT = F/'deca_second_detector_v1', F/'deca_second_tracker_v1', F/'deca_fastpoly_v1', F/'deca_3dmotformer_v1/analysis', F/'deca_published_trackers_v1'
def cam(D): return {'Released greedy': arm(D/'boot/PUB_I%d', D/'PUB/val_I%d'), 'Kalman': arm(D/'boot/KF_I%d', D/'KF/val_I%d'),
                    'Kalman + own gap boxes': arm(D/'boot/KF_PRED_I%d', D/'KF_PRED/val_I%d'),
                    'Fast-Poly': arm(D/'fastpoly/boot/FP_I%d', D/'fastpoly/FP/val_I%d'),
                    'Poly-MOT': arm(D/'published/boot/PM_I%d', D/'published/PM/val_I%d'),
                    'SimpleTrack': arm(D/'published/boot/ST_I%d', D/'published/ST/val_I%d'),
                    'MCTrack': arm(D/'published/boot/MC_I%d', D/'published/MC/val_I%d')}
DET = {
 'centerpoint': {'Released greedy': arm(SD/'boot/PUB_I%d', SD/'PUB/val_I%d'), 'Kalman': arm(SD/'boot/KF_I%d', SD/'KF/val_I%d'),
                 'Kalman + own gap boxes': arm(SD/'boot/KF_PRED_I%d', SD/'KF_PRED/val_I%d'),
                 'Fast-Poly': arm(FP/'boot/FP_I%d', FP/'FP/val_I%d'), '3DMOTFormer': arm(MF/'boot/MF_I%d', MF/'MF/val_I%d'),
                 'Poly-MOT': arm(PT/'boot/PM_I%d', PT/'PM/val_I%d'), 'SimpleTrack': arm(PT/'boot/ST_I%d', PT/'ST/val_I%d'),
                 'MCTrack': arm(PT/'boot/MC_I%d', PT/'MC/val_I%d')},
 'pcpmv': {'Released greedy': {1: (F/'deca_gapfill_v2/boot/BASE_I1', REL), 0: (F/'deca_gapfill_v2/boot/BASE_I0', F/'deca_gapfill_v1/VAL_BASE/val_I0')},
           'Kalman': arm(ST2/'boot/KF_I%d', ST2/'KF/val_I%d'), 'Kalman + own gap boxes': arm(ST2/'boot/KF_PRED_I%d', ST2/'KF_PRED/val_I%d')},
 'monodis': cam(F/'deca_camera_monodis_v1'), 'streampetr': cam(F/'deca_camera_streampetr_v1')}
PUBLISHED = {'Released greedy', 'Fast-Poly', '3DMOTFormer', 'Poly-MOT', 'SimpleTrack', 'MCTrack'}

_v2 = (F/'deca_gapfill_v2/run.py').read_text()
code = _v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')]
dets = sys.argv[1:] or ['centerpoint', 'pcpmv']
rng = np.random.default_rng(SEED); res = {}; pairs_all = []
for det in dets:
    arms = {(t, i): p for t, d in DET[det].items() for i, p in d.items()}
    TB = {}
    for (t, i), (bdir, _) in arms.items():
        sc = json.load(open(bdir/'per_scene.json')); TB[(t, i)] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
    scenes = sorted(set.intersection(*[set(TB[a][c]) for a in TB for c in CLASSES])); K = len(scenes)
    g = dict(TB=TB, scenes=scenes, K=K, np=np, L=L, REC=REC); exec(code, g)
    PP = {(a, c): g['prep'](a, c) for a in TB for c in CLASSES}; amota_vec = g['amota_vec']
    for a, (_, vdir) in arms.items():
        off = json.load(open(vdir/'metrics_summary.json'))['label_metrics']['amota']
        dm = max(abs(off[c] - amota_vec(PP[a, c], np.ones(K))[0]) for c in CLASSES)
        print('VALIDATE %-11s %-24s I%d max |official - recomputed| %.2e' % (det, *a, dm), flush=True); assert dm < 2e-3
    T = list(DET[det]); point = {a: np.mean([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in TB}
    draws = {a: np.zeros(B) for a in TB}
    for b in range(B):
        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        for a in TB: draws[a][b] = np.mean([amota_vec(PP[a, c], w)[0] for c in CLASSES])
        if b % 1000 == 999: print(det, 'draw', b + 1, flush=True)
    def p2(d): return float(min(1.0, 2*min(np.mean(d <= 0), np.mean(d >= 0))))
    pr = []
    for ti, tj in itertools.combinations(T, 2):
        r = {}
        for i, k in ((1, 'on'), (0, 'off')):
            d = 100*(draws[(ti, i)] - draws[(tj, i)])
            r[k] = dict(delta=100*float(point[(ti, i)] - point[(tj, i)]), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=p2(d))
        r.update(det=det, i=ti, j=tj, published=ti in PUBLISHED and tj in PUBLISHED,
                 reversal=bool(np.sign(r['on']['delta']) != np.sign(r['off']['delta'])),
                 ci_opposite=bool((r['on']['ci95'][0] > 0 and r['off']['ci95'][1] < 0) or (r['on']['ci95'][1] < 0 and r['off']['ci95'][0] > 0)),
                 p_pair=max(r['on']['p'], r['off']['p']))
        pr.append(r)
    def ranks(v): return np.argsort(np.argsort(-np.asarray(v)))
    def tau(x, y):
        n = len(x); s = sum(np.sign(x[a] - x[b])*np.sign(y[a] - y[b]) for a, b in itertools.combinations(range(n), 2)); return s/(n*(n - 1)/2)
    tb = np.array([tau(ranks([draws[(t, 1)][b] for t in T]), ranks([draws[(t, 0)][b] for t in T])) for b in range(B)])
    tp = tau(ranks([point[(t, 1)] for t in T]), ranks([point[(t, 0)] for t in T]))
    res[det] = dict(K=K, trackers=T, point={t: dict(on=100*float(point[(t, 1)]), off=100*float(point[(t, 0)])) for t in T},
                    kendall_tau=dict(point=float(tp), ci95=[float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5))]), pairs=pr)
    pairs_all += pr
m = len(pairs_all); order = sorted(range(m), key=lambda k: pairs_all[k]['p_pair']); run_max = 0.
for rank, k in enumerate(order):
    run_max = max(run_max, min(1., (m - rank)*pairs_all[k]['p_pair'])); pairs_all[k]['p_holm'] = run_max
for r in pairs_all: r['significant_reversal'] = bool(r['ci_opposite'] and r['p_holm'] < 0.05)
for det, d in res.items():
    print('== %s  K=%d  Kendall tau %.3f [%.3f, %.3f]' % (det, d['K'], d['kendall_tau']['point'], *d['kendall_tau']['ci95']))
    for r in d['pairs']:
        if r['reversal'] or r['ci_opposite']:
            print('  %-24s vs %-24s on %+.2f [%+.2f,%+.2f]  off %+.2f [%+.2f,%+.2f]  p_holm %.4f  sig %s pub %s' % (
                r['i'], r['j'], r['on']['delta'], *r['on']['ci95'], r['off']['delta'], *r['off']['ci95'], r['p_holm'], r['significant_reversal'], r['published']))
    print('  reversals %d / %d pairs; significant %d; published-only significant %d' % (
        sum(r['reversal'] for r in d['pairs']), len(d['pairs']), sum(r['significant_reversal'] for r in d['pairs']),
        sum(r['significant_reversal'] and r['published'] for r in d['pairs'])))
json.dump(dict(dets=dets, B=B, seed=SEED, family_pairs=m, results=res), open(OUT/('summary_%s.json' % '_'.join(dets)), 'w'), indent=1)
print('DONE', flush=True)
