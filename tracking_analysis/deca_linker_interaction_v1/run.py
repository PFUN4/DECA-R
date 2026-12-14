"""Paired test of linker x interpolation: (linked - unlinked | I1) - (linked - unlinked | I0), seven-class mean and
pedestrian AMOTA points, scene bootstrap (B = 10,000, one weight vector per draw shared by the four arms of a system)."""
import json
from pathlib import Path
import numpy as np
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
B, SEED = 10000, 20261214
SYS = {'Kalman / PCP-MV, rule linker': R/'deca_second_tracker_v1/boot', 'Released greedy / CenterPoint, rule linker': R/'deca_second_detector_v1/boot',
       'Kalman / CenterPoint, rule linker': R/'deca_second_detector_v1/boot', 'Fast-Poly / CenterPoint, rule linker': R/'deca_fastpoly_v1/boot',
       '3DMOTFormer / CenterPoint, rule linker': R/'deca_3dmotformer_v1/analysis/boot', 'Released greedy / PCP-MV, learned linker (tau 0.2)': R/'deca_gapfill_v2/boot'}
ARM = {'Kalman / PCP-MV, rule linker': ('KF_RULE', 'KF'), 'Released greedy / CenterPoint, rule linker': ('PUB_RULE', 'PUB'),
       'Kalman / CenterPoint, rule linker': ('KF_RULE', 'KF'), 'Fast-Poly / CenterPoint, rule linker': ('FP_RULE', 'FP'),
       '3DMOTFormer / CenterPoint, rule linker': ('MF_RULE', 'MF'), 'Released greedy / PCP-MV, learned linker (tau 0.2)': ('LEARN20', 'BASE')}
_v2 = (R/'deca_gapfill_v2/run.py').read_text()
L = 40; REC = np.linspace(0.1, 1, L).round(12)
code = _v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')]
res = {}
for name, d in SYS.items():
    lk, un = ARM[name]; arms = [lk + '_I1', un + '_I1', lk + '_I0', un + '_I0']
    TB = {}
    for a in arms:
        sc = json.load(open(d/a/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
    scenes = sorted(set.intersection(*[set(TB[a][c]) for a in arms for c in CLASSES])); K = len(scenes)
    g = dict(TB=TB, scenes=scenes, K=K, L=L, REC=REC, np=np, CLASSES=CLASSES); exec(code, g)
    PP = {(a, c): g['prep'](a, c) for a in arms for c in CLASSES}; av = g['amota_vec']
    pt = {a: np.array([av(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in arms}
    rng = np.random.default_rng(SEED); dr = {a: np.zeros((B, 7)) for a in arms}
    for b in range(B):
        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        for a in arms:
            for k, c in enumerate(CLASSES): dr[a][b, k] = av(PP[a, c], w)[0]
    out = {}
    for lab, sel in (('mean', slice(None)), ('pedestrian', 4)):
        f = (lambda x: x.mean(-1)) if lab == 'mean' else (lambda x: x[..., 4])
        e1 = 100*(f(pt[arms[0]]) - f(pt[arms[1]])); e0 = 100*(f(pt[arms[2]]) - f(pt[arms[3]]))
        D = 100*((f(dr[arms[0]]) - f(dr[arms[1]])) - (f(dr[arms[2]]) - f(dr[arms[3]])))
        out[lab] = dict(link_I1=float(e1), link_I0=float(e0), interaction=float(e1 - e0),
                        ci95=[float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))], p_le_0=float(np.mean(D <= 0)))
    res[name] = dict(scenes=K, **out)
    m, p = out['mean'], out['pedestrian']
    print('%-52s K=%d mean: I1 %+.2f I0 %+.2f int %+.2f [%+.2f, %+.2f] | ped int %+.2f [%+.2f, %+.2f]' % (
        name, K, m['link_I1'], m['link_I0'], m['interaction'], *m['ci95'], p['interaction'], *p['ci95']), flush=True)
json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
