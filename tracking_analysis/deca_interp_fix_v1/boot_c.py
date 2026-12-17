"""Scene-bootstrap intervals for the gap-fill gain under corrected interpolation weights (NOTES section 42 follow-up).
PRE-REGISTERED (committed before its first run, 17 Dec 2026).
Arms per submission: I1c (devkit weight corrected, GT and predictions interpolated) and I0c (GT interpolated with the corrected
weight, predictions not interpolated); the official I1 / I0 per-scene tables already exist (deca_rank_reversal_v1 inputs).
Per-scene tables come from deca_gapfill_v2's extract(), unchanged, with loaders.interpolate_tracking_boxes given weight 1 - rho
(exactly as run.py / run_gain.py). Each table is validated against its metrics_summary.json (I1c: run.py; I0c: run_gain.py;
|official - recomputed| < 2e-3 per class) before use.
Paired scene bootstrap, B = 10,000, seed 20261217, one weight draw shared by all arms of a submission:
  gain_off = I1 - I0, gain_cor = I1c - I0c, and diff = gain_cor - gain_off (mean of 7 classes, AMOTA points).
Robustness claim tested: wherever the official gain's 95% interval excludes 0, the corrected gain's does too, with the same
sign. Reported as N of M; no Holm (intervals, not a family of tests). Usage: python -I boot_c.py [names...]"""
import sys, json, subprocess
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(F/'PCP-MV/data/nuscenes')
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
B, SEED, L = 10000, 20261217, 40; REC = np.linspace(0.1, 1, L).round(12)
SD, ST2, FPD, MF, PT = F/'deca_second_detector_v1', F/'deca_second_tracker_v1', F/'deca_fastpoly_v1', F/'deca_3dmotformer_v1/analysis', F/'deca_published_trackers_v1'
OFF = {  # name: (result json, official I1 table, official I1 summary dir, official I0 table, official I0 summary dir)
 'PUB_PCP': (F/'PCP-MV/tools/nusc_tracking/res/tracking_result.json', F/'deca_gapfill_v2/boot/BASE_I1', F/'PCP-MV/tools/nusc_tracking/res',
             F/'deca_gapfill_v2/boot/BASE_I0', F/'deca_gapfill_v1/VAL_BASE/val_I0'),
 'KF_PCP': (ST2/'KF/tracking_result.json', ST2/'boot/KF_I1', ST2/'KF/val_I1', ST2/'boot/KF_I0', ST2/'KF/val_I0'),
 'FP_CP': (FPD/'FP/tracking_result.json', FPD/'boot/FP_I1', FPD/'FP/val_I1', FPD/'boot/FP_I0', FPD/'FP/val_I0'),
 'PUB_CP': (SD/'PUB/tracking_result.json', SD/'boot/PUB_I1', SD/'PUB/val_I1', SD/'boot/PUB_I0', SD/'PUB/val_I0'),
 'MF_CP': (MF/'MF/tracking_result.json', MF/'boot/MF_I1', MF/'MF/val_I1', MF/'boot/MF_I0', MF/'MF/val_I0'),
 'KF_CP': (SD/'KF/tracking_result.json', SD/'boot/KF_I1', SD/'KF/val_I1', SD/'boot/KF_I0', SD/'KF/val_I0'),
 'PM_CP': (PT/'PM/tracking_result.json', PT/'boot/PM_I1', PT/'PM/val_I1', PT/'boot/PM_I0', PT/'PM/val_I0'),
 'MC_CP': (PT/'MC/tracking_result.json', PT/'boot/MC_I1', PT/'MC/val_I1', PT/'boot/MC_I0', PT/'MC/val_I0'),
 'ST_CP': (PT/'ST/tracking_result.json', PT/'boot/ST_I1', PT/'ST/val_I1', PT/'boot/ST_I0', PT/'ST/val_I0')}
_v2 = (F/'deca_gapfill_v2/run.py').read_text()

if len(sys.argv) == 4 and sys.argv[1] == 'extract':
    name, armc = sys.argv[2], sys.argv[3]
    import nuscenes.eval.tracking.loaders as TL
    orig = TL.interpolate_tracking_boxes
    TL.interpolate_tracking_boxes = lambda l, r, rr: orig(l, r, 1.0 - rr)   # corrected weight, GT and predictions
    src = _v2[_v2.index('def extract(name, path, interp):'):_v2.index("if len(sys.argv) == 5 and sys.argv[1] == 'extract':")]
    g = dict(CLASSES=CLASSES, DATA=DATA, OUT=OUT, json=json, np=np); exec(src, g)
    g['extract']('%s_%s' % (name, armc), str(OFF[name][0]), 1 if armc == 'I1c' else 0)   # I0c: predictions not interpolated
    sys.exit()

names = sys.argv[1:] or list(OFF)
for n in names:
    for a in ('I1c', 'I0c'):
        d = OUT/'boot'/('%s_%s' % (n, a))
        if (d/'per_scene.json').exists(): continue
        d.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['nice', '-n', '19', sys.executable, '-I', __file__, 'extract', n, a], stdout=open(d/'extract.log', 'w'), stderr=subprocess.STDOUT)
        print('JOB extract', n, a, 'exit', p.returncode, flush=True)
        if p.returncode: sys.exit('extract failed: %s %s' % (n, a))
code = _v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')]
res = json.load(open(OUT/'summary_boot.json')) if (OUT/'summary_boot.json').exists() else {}
rng = np.random.default_rng(SEED)
for n in names:
    _, t1, s1, t0, s0 = OFF[n]
    arms = {'I1': (t1, s1), 'I0': (t0, s0), 'I1c': (OUT/'boot'/(n + '_I1c'), OUT/n/'val_I1c'), 'I0c': (OUT/'boot'/(n + '_I0c'), OUT/n/'val_I0c')}
    TB = {}
    for a, (bd, _) in arms.items():
        sc = json.load(open(bd/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
    scenes = sorted(set.intersection(*[set(TB[a][c]) for a in TB for c in CLASSES])); K = len(scenes)
    g = dict(TB=TB, scenes=scenes, K=K, np=np, L=L, REC=REC); exec(code, g)
    PP = {(a, c): g['prep'](a, c) for a in TB for c in CLASSES}; av = g['amota_vec']
    for a, (_, vd) in arms.items():
        off = json.load(open(vd/'metrics_summary.json'))['label_metrics']['amota']
        dm = max(abs(off[c] - av(PP[a, c], np.ones(K))[0]) for c in CLASSES)
        print('VALIDATE %-8s %-4s max |official - recomputed| %.2e' % (n, a, dm), flush=True); assert dm < 2e-3
    pt = {a: 100*np.mean([av(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in TB}
    dr = {a: np.zeros(B) for a in TB}
    for b in range(B):
        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        for a in TB: dr[a][b] = 100*np.mean([av(PP[a, c], w)[0] for c in CLASSES])
    def ci(d): return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    go, gc = dr['I1'] - dr['I0'], dr['I1c'] - dr['I0c']
    r = dict(K=K, gain_official=dict(delta=pt['I1'] - pt['I0'], ci95=ci(go)), gain_corrected=dict(delta=pt['I1c'] - pt['I0c'], ci95=ci(gc)),
             diff=dict(delta=(pt['I1c'] - pt['I0c']) - (pt['I1'] - pt['I0']), ci95=ci(gc - go)))
    ex = lambda c: (c[0] > 0) - (c[1] < 0)
    r['official_excludes0'] = bool(ex(r['gain_official']['ci95'])); r['holds'] = (not r['official_excludes0']) or ex(r['gain_corrected']['ci95']) == ex(r['gain_official']['ci95'])
    res[n] = r
    print('%-8s gain official %+.2f [%+.2f, %+.2f]  corrected %+.2f [%+.2f, %+.2f]  diff %+.2f [%+.2f, %+.2f]  holds %s' % (
        n, r['gain_official']['delta'], *r['gain_official']['ci95'], r['gain_corrected']['delta'], *r['gain_corrected']['ci95'],
        r['diff']['delta'], *r['diff']['ci95'], r['holds']), flush=True)
    json.dump(res, open(OUT/'summary_boot.json', 'w'), indent=1)
m = [k for k, v in res.items() if v['official_excludes0']]
print('ROBUSTNESS: %d of %d submissions with an official gain interval excluding 0 keep it under corrected weights' % (
    sum(res[k]['holds'] for k in m), len(m)), flush=True)
print('DONE', flush=True)
