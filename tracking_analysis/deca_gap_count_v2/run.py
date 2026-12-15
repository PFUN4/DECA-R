"""Boxes the nuScenes devkit (v1.1.11, tracking_nips_2019) actually interpolates, counted inside the evaluator.
v1 counted interior gaps in the raw submission; the devkit filters boxes (class range, bike racks) BEFORE building
tracks, and groups by tracking_id only, so filtering opens gaps v1 missed (3DMOTFormer: v1 0, devkit 518).
Counts are taken by instrumenting loaders.interpolate_tracking_boxes during TrackingEval.__init__, for predictions and GT."""
import sys, json, collections
from pathlib import Path
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(R/'PCP-MV/data/nuscenes')
SUB = {'Released greedy / PCP-MV': R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json',
       'Kalman / PCP-MV': R/'deca_second_tracker_v1/KF/tracking_result.json',
       'Kalman+own boxes / PCP-MV': R/'deca_second_tracker_v1/KF_PRED/tracking_result.json',
       'Released greedy / CenterPoint': R/'deca_second_detector_v1/PUB/tracking_result.json',
       'Kalman / CenterPoint': R/'deca_second_detector_v1/KF/tracking_result.json',
       'Kalman+own boxes / CenterPoint': R/'deca_second_detector_v1/KF_PRED/tracking_result.json',
       'Fast-Poly / CenterPoint': R/'deca_fastpoly_v1/FP/tracking_result.json',
       '3DMOTFormer / CenterPoint': R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json'}
for t, n in (('PM', 'Poly-MOT'), ('ST', 'SimpleTrack'), ('MC', 'MCTrack')):
    p = R/'deca_published_trackers_v1'/t/'tracking_result.json'
    if p.exists(): SUB[n + ' / CenterPoint'] = p
if len(sys.argv) == 3 and sys.argv[1] == 'one':
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    name = sys.argv[2]; S = {'gt': None}; C = {True: collections.Counter(), False: collections.Counter()}
    G = {True: collections.Counter(), False: collections.Counter()}; oib = TL.interpolate_tracking_boxes; oct_ = TL.create_tracks
    def ib(l, r, rr):
        C[S['gt']][r.tracking_name] += 1; return oib(l, r, rr)
    def ct(b, nusc, split, gt):
        S['gt'] = bool(gt)
        try:
            tr = oct_(b, nusc, split, gt); return tr
        finally: S['gt'] = None
    TL.interpolate_tracking_boxes = ib; E.create_tracks = ct
    ev = E.TrackingEval.__new__(E.TrackingEval)
    E.TrackingEval.__init__(ev, config=config_factory('tracking_nips_2019'), result_path=str(SUB[name]), eval_set='val',
                            output_dir=str(OUT/'tmp'), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    for gt in (True, False):   # boxes after filtering, before interpolation = total in tracks minus filled
        tot = collections.Counter()
        for sc in (ev.tracks_gt if gt else ev.tracks_pred).values():
            for bx in sc.values():
                for b in bx: tot[b.tracking_name] += 1
        G[gt] = tot
    o = {k: dict(filled=dict(C[gt]), total_in_tracks=dict(G[gt])) for k, gt in (('gt', True), ('pred', False))}
    print(json.dumps(o)); sys.exit()
import subprocess
res = json.load(open(OUT/'summary.json')) if (OUT/'summary.json').exists() else {}
for name in SUB:
    if name in res: continue
    p = subprocess.run(['nice', '-n', '19', sys.executable, __file__, 'one', name], capture_output=True, text=True)
    if p.returncode: print('FAIL', name, p.stderr[-2000:], flush=True); sys.exit(1)
    o = json.loads(p.stdout.strip().splitlines()[-1]); res[name] = o
    f = sum(o['pred']['filled'].values()); t = sum(o['pred']['total_in_tracks'].values())
    print('%-34s pred filled %7d of %8d (%.4f)  ped %6d  gt filled %d' % (name, f, t, f/t, o['pred']['filled'].get('pedestrian', 0),
          sum(o['gt']['filled'].values())), flush=True)
    json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
