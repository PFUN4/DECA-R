"""Official AMOTA with the devkit's interpolation weight corrected (I1c): devkit v1.1.11 loaders.interpolate_tracks passes
rho = (t_r - t)/(t_r - t_l) as the weight of the RIGHT box (devkit issue #1141), which mirrors filled positions in time in
gaps of >= 2 frames. I1c passes 1 - rho, i.e. true linear interpolation, for ground truth and predictions alike.
Everything else is the official tracking_nips_2019 evaluation. Compared with the existing official (I1) runs."""
import sys, json, subprocess, time
from pathlib import Path
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent
DATA = str(R/'PCP-MV/data/nuscenes')
SUB = {'PUB_PCP': (R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json', R/'PCP-MV/tools/nusc_tracking/res'),
       'KF_PCP': (R/'deca_second_tracker_v1/KF/tracking_result.json', R/'deca_second_tracker_v1/KF/val_I1'),
       'FP_CP': (R/'deca_fastpoly_v1/FP/tracking_result.json', R/'deca_fastpoly_v1/FP/val_I1'),
       'PUB_CP': (R/'deca_second_detector_v1/PUB/tracking_result.json', R/'deca_second_detector_v1/PUB/val_I1'),
       'MF_CP': (R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json', R/'deca_3dmotformer_v1/analysis/MF/val_I1'),
       'KF_CP': (R/'deca_second_detector_v1/KF/tracking_result.json', R/'deca_second_detector_v1/KF/val_I1'),
       'PM_CP': (R/'deca_published_trackers_v1/PM/tracking_result.json', R/'deca_published_trackers_v1/PM/val_I1'),
       'MC_CP': (R/'deca_published_trackers_v1/MC/tracking_result.json', R/'deca_published_trackers_v1/MC/val_I1'),
       'ST_CP': (R/'deca_published_trackers_v1/ST/tracking_result.json', R/'deca_published_trackers_v1/ST/val_I1')}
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
