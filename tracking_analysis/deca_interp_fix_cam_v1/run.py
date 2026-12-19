"""E3 (19 Dec 2026, PRE-REGISTERED, committed before its first run; DECA-R/report/preregistration_tits_2026-12-19.md):
the corrected-weight analysis of deca_interp_fix_v1, unchanged except that SUB/OFF list the 12 camera-only submissions.
Original description follows.
Official AMOTA with the devkit's interpolation weight corrected (I1c): devkit v1.1.11 loaders.interpolate_tracks passes
rho = (t_r - t)/(t_r - t_l) as the weight of the RIGHT box (devkit issue #1141), which mirrors filled positions in time in
gaps of >= 2 frames. I1c passes 1 - rho, i.e. true linear interpolation, for ground truth and predictions alike.
Everything else is the official tracking_nips_2019 evaluation. Compared with the existing official (I1) runs."""
import sys, json, subprocess, time
from pathlib import Path
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent
DATA = str(R/'PCP-MV/data/nuscenes')
SUB = {}
for _k, _D in (('MD', R/'deca_camera_monodis_v1'), ('SP', R/'deca_camera_streampetr_v1')):
    for _t, _p in (('PUB', 'PUB'), ('KF', 'KF'), ('FP', 'fastpoly/FP'), ('PM', 'published/PM'), ('MC', 'published/MC'), ('ST', 'published/ST')):
        SUB['%s_%s' % (_t, _k)] = (_D/_p/'tracking_result.json', _D/_p/'val_I1')
if len(sys.argv) == 3 and sys.argv[1] == 'eval':
    import nuscenes.eval.tracking.loaders as TL
    import nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    orig = TL.interpolate_tracking_boxes
    TL.interpolate_tracking_boxes = lambda l, r, rr: orig(l, r, 1.0 - rr)      # weight of the right box = (t - t_l)/(t_r - t_l)
    name = sys.argv[2]; od = OUT/name/'val_I1c'; od.mkdir(parents=True, exist_ok=True)
    E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(SUB[name][0]), eval_set='val',
                   output_dir=str(od), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main(render_curves=False)
    sys.exit()
CL = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
res = {}
for name in SUB:
    od = OUT/name/'val_I1c'
    if not (od/'metrics_summary.json').exists():
        od.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['nice', '-n', '19', sys.executable, __file__, 'eval', name], stdout=open(od/'eval.log', 'w'), stderr=subprocess.STDOUT)
        print('JOB', name, 'exit', p.returncode, flush=True)
        if p.returncode: continue
    a = json.load(open(od/'metrics_summary.json'))['label_metrics']['amota']; b = json.load(open(SUB[name][1]/'metrics_summary.json'))['label_metrics']['amota']
    d = {c: 100*(a[c] - b[c]) for c in CL}; d['mean'] = sum(d.values())/7
    res[name] = dict(I1c={c: 100*a[c] for c in CL}, I1={c: 100*b[c] for c in CL}, delta=d)
    print('%-8s I1c - I1: mean %+.3f  ' % (name, d['mean']) + ' '.join('%s %+.2f' % (c[:4], d[c]) for c in CL), flush=True)
    json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
