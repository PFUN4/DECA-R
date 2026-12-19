"""E5b analysis. PRE-REGISTERED (committed before any noisy run, 19 Dec 2026).
Per tracker T in {PUB (released greedy), KF (Kalman)} and SIGMA in {0, 0.25, 0.5, 1.0, 2.0}: gain G_T(SIGMA) = AMOTA I1 - I0
(mean of 7 classes). One paired scene bootstrap (B = 10,000, seed 20261219) shared by every arm of every SIGMA.
H5a (primary): G_T(SIGMA) - G_T(0) < 0, tested two-sided for the 8 contrasts (4 SIGMA x 2 trackers), Holm alpha 0.05.
H5b (sign): G_T(SIGMA) has a 95% interval entirely below 0 for some SIGMA <= 2.0 (reproduces the camera sign).
Reading, fixed in advance: a camera detector's equivalent added noise is sigma_add = sqrt(max(sigma_cam^2 - sigma_cp^2, 0)),
sigma_x = (median |radial error| of detector x, summary_measure.json) / 0.6745 (the median of a half-normal); localisation
error alone reproduces that detector's effect for tracker T if H5a holds at the grid SIGMA nearest sigma_add and G_T there is <= 0 at the point estimate;
if not, the camera penalty is not explained by localisation error alone. Every table is validated against its official
metrics_summary.json (< 2e-3 per class). Usage: python -I analyse_noise.py"""
import json, itertools
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); HERE = Path(__file__).resolve().parent
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
B, SEED, L = 10000, 20261219, 40; REC = np.linspace(0.1, 1, L).round(12)
SIG = {0.0: F/'deca_second_detector_v1'}; SIG.update({s: HERE/('s%03d' % round(100*s)) for s in (0.25, 0.5, 1.0, 2.0)})
arms = {(s, t, i): (d/'boot'/('%s_I%d' % (t, i)), d/t/('val_I%d' % i)) for s, d in SIG.items() for t in ('PUB', 'KF') for i in (1, 0)}
TB = {}
for a, (bd, _) in arms.items():
    sc = json.load(open(bd/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in TB for c in CLASSES])); K = len(scenes); assert K == 150, K
_v2 = (F/'deca_gapfill_v2/run.py').read_text()
g = dict(TB=TB, scenes=scenes, K=K, np=np, L=L, REC=REC)
exec(_v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')], g)
PP = {(a, c): g['prep'](a, c) for a in TB for c in CLASSES}; av = g['amota_vec']
for a, (_, vd) in arms.items():
    off = json.load(open(vd/'metrics_summary.json'))['label_metrics']['amota']
    dm = max(abs(off[c] - av(PP[a, c], np.ones(K))[0]) for c in CLASSES); print('VALIDATE', a, '%.2e' % dm, flush=True); assert dm < 2e-3
pt = {a: 100*np.mean([av(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in TB}
rng = np.random.default_rng(SEED); dr = {a: np.zeros(B) for a in TB}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in TB: dr[a][b] = 100*np.mean([av(PP[a, c], w)[0] for c in CLASSES])
ci = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
p2 = lambda d: float(max(1/B, min(1., 2*min(np.mean(d <= 0), np.mean(d >= 0)))))
res = {'gain': {}, 'contrast': []}
for t in ('PUB', 'KF'):
    for s in SIG:
        gp = pt[(s, t, 1)] - pt[(s, t, 0)]; gd = dr[(s, t, 1)] - dr[(s, t, 0)]
        res['gain']['%s %.2f' % (t, s)] = dict(delta=float(gp), ci95=ci(gd), below0=bool(ci(gd)[1] < 0))
        if s > 0:
            g0 = dr[(0.0, t, 1)] - dr[(0.0, t, 0)]; d = gd - g0
            res['contrast'].append(dict(tracker=t, sigma=s, delta=float(gp - (pt[(0.0, t, 1)] - pt[(0.0, t, 0)])), ci95=ci(d), p=p2(d)))
m = len(res['contrast']); run = 0.
for r_, k in enumerate(sorted(range(m), key=lambda k: res['contrast'][k]['p'])):
    run = max(run, min(1., (m - r_)*res['contrast'][k]['p'])); res['contrast'][k]['p_holm'] = run; res['contrast'][k]['H5a'] = bool(run < 0.05 and res['contrast'][k]['delta'] < 0)
for k, v in res['gain'].items(): print('GAIN %-8s %+.2f [%+.2f, %+.2f]%s' % (k, v['delta'], *v['ci95'], '  below 0' if v['below0'] else ''))
for r in res['contrast']: print('DELTA %-3s sigma %.2f  %+.2f [%+.2f, %+.2f] p %.4f holm %.4f H5a %s' % (r['tracker'], r['sigma'], r['delta'], *r['ci95'], r['p'], r['p_holm'], r['H5a']))
ms = json.load(open(HERE/'summary_measure.json'))
for cam in ('MonoDIS', 'StreamPETR'):
    sc_, sp_ = ms[cam]['pooled']['median_radial']/0.6745, ms['CenterPoint']['pooled']['median_radial']/0.6745
    er = float(np.sqrt(max(sc_**2 - sp_**2, 0.))); s_ = min([s for s in SIG if s > 0], key=lambda s: abs(s - er))
    for t in ('PUB', 'KF'):
        c = [r for r in res['contrast'] if r['tracker'] == t and r['sigma'] == s_][0]; gv = res['gain']['%s %.2f' % (t, s_)]['delta']
        res.setdefault('reading', []).append(dict(camera=cam, sigma_add=er, sigma=s_, tracker=t, H5a=c['H5a'], gain=gv,
                                                  reproduces=bool(c['H5a'] and gv <= 0)))
        print('READING %-10s sigma_add %.2f -> grid sigma %.2f  %-3s H5a %s gain %+.2f  reproduces %s' % (cam, er, s_, t, c['H5a'], gv, c['H5a'] and gv <= 0))
json.dump(res, open(HERE/'summary_noise.json', 'w'), indent=1); print('DONE', flush=True)
