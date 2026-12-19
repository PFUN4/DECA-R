"""E2. Do margins between trackers change significantly when evaluator interpolation is turned off? And does the same
tracker's interpolation effect differ significantly between detectors?
PRE-REGISTERED (this file committed before its first run, 19 Dec 2026; DECA-R/report/preregistration_tits_2026-12-19.md).
Inputs: the per-scene tables of deca_rank_reversal_v1 (same 4 detectors, same trackers at their authors' settings, no linker
arms), each validated against its official metrics_summary.json (< 2e-3 per class) as there.
ONE paired scene bootstrap over the scenes common to all four detectors (all are nuScenes val; K expected 150), B = 10,000,
seed 20261219, one scene-weight draw shared by EVERY arm of EVERY detector, so cross-detector contrasts are paired.
Family M (margin change), one test per unordered tracker pair per detector (73 pairs):
  dM_ij = (A_i - A_j)_on - (A_i - A_j)_off = G_i - G_j,  G = AMOTA_I1 - AMOTA_I0 (mean of 7 classes, AMOTA points).
Family X (cross-detector), one test per tracker per unordered pair of detectors on which it was run (30 contrasts):
  dX_t,ab = G_t,a - G_t,b.
p two-sided from the bootstrap, 2 min(P(d<=0), P(d>=0)), floored at 1/B; Holm (alpha 0.05) within each family.
Named contrasts reported in the text (chosen before running, from point estimates already known):
  M: MCTrack vs 3DMOTFormer on CenterPoint (point 2.10); X: MCTrack CenterPoint vs MonoDIS (point 4.21).
Usage: python -I run.py"""
import json, itertools
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent
_rr = (F/'deca_rank_reversal_v1/run.py').read_text()
g = {'__file__': str(F/'deca_rank_reversal_v1/run.py')}
exec(_rr[:_rr.index('_v2 = ')], g)                       # DET, CLASSES, L, REC, PUBLISHED: the rank test's exact inputs
DET, CLASSES, L, REC = g['DET'], g['CLASSES'], g['L'], g['REC']
B, SEED = 10000, 20261219
_v2 = (F/'deca_gapfill_v2/run.py').read_text()
code = _v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')]
TB = {}
for det, d in DET.items():
    for t, arms in d.items():
        for i, (bdir, _) in arms.items():
            sc = json.load(open(bdir/'per_scene.json')); TB[(det, t, i)] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in TB for c in CLASSES])); K = len(scenes)
print('arms', len(TB), 'common scenes', K, flush=True); assert K == 150, K
gg = dict(TB=TB, scenes=scenes, K=K, np=np, L=L, REC=REC); exec(code, gg)
PP = {(a, c): gg['prep'](a, c) for a in TB for c in CLASSES}; amota_vec = gg['amota_vec']
for a in TB:
    off = json.load(open(DET[a[0]][a[1]][a[2]][1]/'metrics_summary.json'))['label_metrics']['amota']
    dm = max(abs(off[c] - amota_vec(PP[a, c], np.ones(K))[0]) for c in CLASSES)
    print('VALIDATE %-11s %-24s I%d %.2e' % (*a, dm), flush=True); assert dm < 2e-3
point = {a: 100*np.mean([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in TB}
rng = np.random.default_rng(SEED); draws = {a: np.zeros(B) for a in TB}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in TB: draws[a][b] = 100*np.mean([amota_vec(PP[a, c], w)[0] for c in CLASSES])
    if b % 1000 == 999: print('draw', b + 1, flush=True)
def G(det, t): return point[(det, t, 1)] - point[(det, t, 0)], draws[(det, t, 1)] - draws[(det, t, 0)]
def test(pt, d): return dict(delta=float(pt), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                             p=float(max(1.0/B, min(1.0, 2*min(np.mean(d <= 0), np.mean(d >= 0))))))
def holm(rows):
    m = len(rows); run = 0.
    for r_, k in enumerate(sorted(range(m), key=lambda k: rows[k]['p'])):
        run = max(run, min(1., (m - r_)*rows[k]['p'])); rows[k]['p_holm'] = run; rows[k]['significant'] = run < 0.05
FM = []
for det, d in DET.items():
    for ti, tj in itertools.combinations(list(d), 2):
        (pi, di), (pj, dj) = G(det, ti), G(det, tj)
        FM.append(dict(det=det, i=ti, j=tj, on=float(point[(det, ti, 1)] - point[(det, tj, 1)]),
                       off=float(point[(det, ti, 0)] - point[(det, tj, 0)]), **test(pi - pj, di - dj)))
FX = []
trackers = sorted({t for d in DET.values() for t in d})
for t in trackers:
    ds = [det for det in DET if t in DET[det]]
    for a, b_ in itertools.combinations(ds, 2):
        (pa, da), (pb, db) = G(a, t), G(b_, t)
        FX.append(dict(tracker=t, a=a, b=b_, gain_a=float(pa), gain_b=float(pb), **test(pa - pb, da - db)))
holm(FM); holm(FX)
print('== Family M: %d pairs, %d significant after Holm' % (len(FM), sum(r['significant'] for r in FM)))
for r in sorted(FM, key=lambda r: r['p']):
    print('  %-10s %-24s vs %-24s on %+.2f off %+.2f  dM %+.2f [%+.2f, %+.2f] p %.4f holm %.4f %s' % (
        r['det'], r['i'], r['j'], r['on'], r['off'], r['delta'], *r['ci95'], r['p'], r['p_holm'], '*' if r['significant'] else ''))
print('== Family X: %d contrasts, %d significant after Holm' % (len(FX), sum(r['significant'] for r in FX)))
for r in sorted(FX, key=lambda r: r['p']):
    print('  %-24s %-11s %+.2f vs %-11s %+.2f  dX %+.2f [%+.2f, %+.2f] p %.4f holm %.4f %s' % (
        r['tracker'], r['a'], r['gain_a'], r['b'], r['gain_b'], r['delta'], *r['ci95'], r['p'], r['p_holm'], '*' if r['significant'] else ''))
json.dump(dict(B=B, seed=SEED, K=K, family_M=FM, family_X=FX), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
