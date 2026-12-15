"""Split of deca_interp_fix_v1 (I1c = devkit interpolation weight corrected for GT and predictions together).
3DMOTFormer, whose submission has no interior gaps, still moved (+0.13), so the GT side matters too. Here:
  I1p  corrected weight for predictions only (GT as the official devkit)
  I1g  corrected weight for GT only (predictions as the official devkit)
  I1n  harness control: the same wrappers with NO correction; must reproduce the official I1 exactly.
The first sanity check (I1p for MF_CP == I1) rested on a false premise: the devkit does interpolate 518 3DMOTFormer
prediction boxes (gaps opened by its range filtering; see deca_gap_count_v2). Replaced by the I1n harness control.
Note: p and g each make GT and predictions disagree about filled positions; they decompose I1c, they are not evaluators."""
import sys, json, subprocess, threading
from pathlib import Path
OUT = Path(__file__).resolve().parent
exec(open(OUT/'run.py').read().split("if len(sys.argv) == 3 and sys.argv[1] == 'eval':")[0])   # R, DATA, SUB
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    name, side = sys.argv[2], sys.argv[3]; orig_ib = TL.interpolate_tracking_boxes; orig_ct = TL.create_tracks; S = {'gt': None}
    def ib(l, r, rr):
        fix = (side == 'p' and S['gt'] is False) or (side == 'g' and S['gt'] is True)
        return orig_ib(l, r, 1.0 - rr if fix else rr)
    def ct(all_boxes, nusc, eval_split, gt):
        S['gt'] = bool(gt)
        try: return orig_ct(all_boxes, nusc, eval_split, gt)
        finally: S['gt'] = None
    TL.interpolate_tracking_boxes = ib; E.create_tracks = ct
    od = OUT/name/('val_I1' + side); od.mkdir(parents=True, exist_ok=True)
    E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(SUB[name][0]), eval_set='val',
                   output_dir=str(od), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main(render_curves=False)
    sys.exit()
CL = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
jobs = [('MF_CP', 'n')] + [(n, s) for s in ('p', 'g') for n in ('MF_CP', 'PUB_PCP', 'KF_PCP', 'FP_CP', 'PUB_CP', 'KF_CP')]
def work(q):
    while q:
        n, s = q.pop(0); od = OUT/n/('val_I1' + s)
        if (od/'metrics_summary.json').exists(): continue
        od.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['nice', '-n', '19', sys.executable, __file__, 'eval', n, s], stdout=open(od/'eval.log', 'w'), stderr=subprocess.STDOUT)
        print('JOB', n, s, 'exit', p.returncode, flush=True)
q = list(jobs); T = [threading.Thread(target=work, args=(q,)) for _ in range(2)]
[t.start() for t in T]; [t.join() for t in T]
res = {}
for n in SUB:
    b = json.load(open(SUB[n][1]/'metrics_summary.json'))['label_metrics']['amota']; res[n] = {}
    for s in ('c', 'p', 'g', 'n'):
        f = OUT/n/('val_I1' + s)/'metrics_summary.json'
        if not f.exists(): continue
        a = json.load(open(f))['label_metrics']['amota']; d = {c: 100*(a[c] - b[c]) for c in CL}; d['mean'] = sum(d.values())/7
        res[n][s] = d
    print('%-8s ' % n + '  '.join('I1%s-I1 %+.3f (ped %+.2f)' % (s, v['mean'], v['pedestrian']) for s, v in res[n].items()), flush=True)
json.dump(res, open(OUT/'summary_split.json', 'w'), indent=1)
assert max(abs(v) for v in res['MF_CP']['n'].values()) < 1e-9, 'harness control failed: no-fix wrapper differs from official I1'
print('HARNESS CONTROL OK: wrapper without correction reproduces official I1 exactly'); print('DONE', flush=True)
