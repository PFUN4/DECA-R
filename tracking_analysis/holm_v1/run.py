"""Holm-Bonferroni adjustment of the paper's paired-bootstrap comparisons, one family per claim.
p is the two-sided bootstrap p: 2*min(p_le_0, 1 - p_le_0), floored at 1/B (B = 10,000), from the committed summaries.
Each family is the set of tests behind one claim of the paper; families are adjusted separately (alpha = 0.05)."""
import json, sys
from pathlib import Path
RES = Path(__file__).resolve().parents[2]/'results'; B = 10000
def L(p): return json.load(open(RES/p/'summary.json'))
def bt(src, key, path=('bootstrap',)):
    d = L(src)
    for k in path: d = d[k]
    m = d[key]['mean']; q = m['p_le_0']
    return dict(delta=m['delta'], ci95=m['ci95'], p=max(2*min(q, 1 - q), 1/B))
pub = lambda k: 'deca_published_trackers_v1/' + k
F = {
 'gapfill (I1 - I0)': [
   ('Released greedy / PCP-MV', bt('deca_second_tracker_v1', 'BASE_I1 - BASE_I0')),
   ('Kalman / PCP-MV', bt('deca_second_tracker_v1', 'KF_I1 - KF_I0')),
   ('Fast-Poly / CP', bt('deca_fastpoly_v1', 'FP_I1 - FP_I0')),
   ('Released greedy / CP', bt('deca_second_detector_v1', 'PUB_I1 - PUB_I0')),
   ('Kalman / CP', bt('deca_second_detector_v1', 'KF_I1 - KF_I0')),
   ('3DMOTFormer / CP', bt('deca_3dmotformer_v1', 'MF_I1 - MF_I0')),
   ('Poly-MOT / CP', bt(pub('PM'), 'PM_I1 - PM_I0')),
   ('MCTrack / CP', bt(pub('MC'), 'MC_I1 - MC_I0'))],
 'own predicted boxes (vs no own boxes or vs all six frames)': [
   ('KF_PRED - KF / PCP-MV', bt('deca_second_tracker_v1', 'KF_PRED_I1 - KF_I1')),
   ('KF_PRED - KF / CP', bt('deca_second_detector_v1', 'KF_PRED_I1 - KF_I1')),
   ('gamma 0.01, all - KF', bt('deca_pred_score_v1', 'KF_P01_I1 - KF_I1')),
   ('gamma 0.5, interior (hindsight) - KF', bt('deca_pred_score_v1', 'KF_P05_INT_I1 - KF_I1')),
   ('gamma 0.01, interior (hindsight) - KF', bt('deca_pred_score_v1', 'KF_P01_INT_I1 - KF_I1'))] +
   [('H%d - KF' % h, bt('deca_pred_horizon_v1', 'KF_H%d_I1 - KF_I1' % h)) for h in (1, 2, 3)] +
   [('H%d - KF_PRED' % h, bt('deca_pred_horizon_v1', 'KF_H%d_I1 - KF_PRED_I1' % h)) for h in (1, 2, 3)],
 'rule linker (I1)': [
   ('Kalman / PCP-MV', bt('deca_second_tracker_v1', 'KF_RULE_I1 - KF_I1')),
   ('Released greedy / CP', bt('deca_second_detector_v1', 'PUB_RULE_I1 - PUB_I1')),
   ('Kalman / CP', bt('deca_second_detector_v1', 'KF_RULE_I1 - KF_I1')),
   ('Fast-Poly / CP', bt('deca_fastpoly_v1', 'FP_RULE_I1 - FP_I1')),
   ('3DMOTFormer / CP', bt('deca_3dmotformer_v1', 'MF_RULE_I1 - MF_I1')),
   ('Poly-MOT / CP', bt(pub('PM'), 'PM_RULE_I1 - PM_I1')),
   ('MCTrack / CP', bt(pub('MC'), 'MC_RULE_I1 - MC_I1'))],
}
LI = L('deca_linker_interaction_v1')
F['linker x interpolation interaction'] = [(k, dict(delta=v['mean']['interaction'], ci95=v['mean']['ci95'],
    p=max(2*min(v['mean']['p_le_0'], 1 - v['mean']['p_le_0']), 1/B))) for k, v in LI.items()]
if (RES/pub('ST')/'summary.json').exists():
    F['gapfill (I1 - I0)'].append(('SimpleTrack / CP', bt(pub('ST'), 'ST_I1 - ST_I0')))
    F['rule linker (I1)'].append(('SimpleTrack / CP', bt(pub('ST'), 'ST_RULE_I1 - ST_I1')))
CAM = [('Released greedy', '', 'PUB'), ('Kalman', '', 'KF'), ('Fast-Poly', '_fastpoly', 'FP'),
       ('Poly-MOT', '_published_PM', 'PM'), ('MCTrack', '_published_MC', 'MC'), ('SimpleTrack', '_published_ST', 'ST')]
if all((RES/('deca_camera_%s_v1' % d)).is_dir() for d in ('monodis', 'streampetr')):
    F['gapfill camera (I1 - I0)'] = [(n_, bt(src, '%s_I1 - %s_I0' % (k, k))) for n_, src, k in
         [('%s / %s' % (t, dn), 'deca_camera_%s_v1%s' % (d, sfx), k) for d, dn in (('monodis', 'MonoDIS'), ('streampetr', 'StreamPETR')) for t, sfx, k in CAM]]
    F['gapfill all four detectors (I1 - I0)'] = F['gapfill (I1 - I0)'] + F['gapfill camera (I1 - I0)']
    F['rule linker camera (I1)'] = [(n_, bt(src, '%s_RULE_I1 - %s_I1' % (k, k))) for n_, src, k in
         [('%s / %s' % (t, dn), 'deca_camera_%s_v1%s' % (d, sfx), k) for d, dn in (('monodis', 'MonoDIS'), ('streampetr', 'StreamPETR')) for t, sfx, k in CAM]]
out = {}; md = ['# Holm-adjusted paired-bootstrap tests (mean of 7 classes, AMOTA points)', '']
for fam, rows in F.items():
    m = len(rows); order = sorted(range(m), key=lambda i: rows[i][1]['p']); adj = [0]*m; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r)*rows[i][1]['p'])); adj[i] = run
    out[fam] = [dict(name=n, **d, p_holm=adj[i], sig_raw=d['p'] < 0.05, sig_holm=adj[i] < 0.05) for i, (n, d) in enumerate(rows)]
    md += ['## %s (%d tests)' % (fam, m), '', '| Comparison | Delta | 95% CI | p | p (Holm) | Holm sig. |', '|---|---|---|---|---|---|']
    for r in out[fam]:
        md.append('| %s | %+.2f | [%+.2f, %+.2f] | %.4f | %.4f | %s |' % (r['name'], r['delta'], *r['ci95'],
                  r['p'], r['p_holm'], 'yes' if r['sig_holm'] else 'no'))   # all summaries store AMOTA points
    md.append('')
json.dump(out, open(RES/'holm_v1'/'summary.json', 'w'), indent=1)
open(RES/'holm_v1'/'holm.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
