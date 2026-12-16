"""Where do the evaluator's filled boxes land? nuScenes devkit 1.1.11 (tracking_nips_2019), val.
The devkit fills every interior gap of a predicted (and GT) track by linear interpolation (loaders.interpolate_tracks), but
its weight right_ratio = (t_right - t)/(t_right - t_left) is applied to the RIGHT box, i.e. reversed in time: for a gap of
g >= 2 missing key frames the k-th filled box is placed where the object was at step g+1-k (verified with a constant-speed
toy track; reported upstream as nuscenes-devkit issue #1141, fix PR #1192 open; master unchanged when checked 16 Dec 2026).
One-frame gaps (midpoint) are unaffected.
For each submission we replay the devkit's own loop (same iteration order, same interpolate_tracking_boxes, so the
evaluation is unchanged; checked against deca_gap_count_v2 counts) and record, for every filled PREDICTED box: class,
gap length g, the box the devkit places (official) and the time-correct box (weight (t - t_left)/(t_right - t_left) on the
right box). Against the evaluator's own GT tracks (as the official metric sees them) we report the share of filled boxes
within 2 m (tracking_nips_2019 dist_th_tp, centre distance in x-y) of a same-class GT box, official vs time-correct, by g.
Threshold-free diagnostic of placement, NOT a decomposition of AMOTA (no score thresholds, no one-to-one assignment).
'covered' = that GT also has an original (non-filled) predicted box of the class within 2 m: a filled box there cannot
recover a miss. Usage: python -I run.py [names...]  (no args: all in SUB; skips names already in summary.json)."""
import sys, json, collections, subprocess
from bisect import bisect
from pathlib import Path
import numpy as np
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(R/'PCP-MV/data/nuscenes')
SUB = {'Released greedy / PCP-MV': R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json',
       'Kalman / PCP-MV': R/'deca_second_tracker_v1/KF/tracking_result.json',
       'Kalman+own boxes / PCP-MV': R/'deca_second_tracker_v1/KF_PRED/tracking_result.json',
       'Released greedy / CenterPoint': R/'deca_second_detector_v1/PUB/tracking_result.json',
       'Kalman / CenterPoint': R/'deca_second_detector_v1/KF/tracking_result.json',
       'Kalman+own boxes / CenterPoint': R/'deca_second_detector_v1/KF_PRED/tracking_result.json',
       'Fast-Poly / CenterPoint': R/'deca_fastpoly_v1/FP/tracking_result.json',
       '3DMOTFormer / CenterPoint': R/'deca_3dmotformer_v1/analysis/MF/tracking_result.json',
       'Poly-MOT / CenterPoint': R/'deca_published_trackers_v1/PM/tracking_result.json',
       'SimpleTrack / CenterPoint': R/'deca_published_trackers_v1/ST/tracking_result.json',
       'MCTrack / CenterPoint': R/'deca_published_trackers_v1/MC/tracking_result.json'}
for det, d in (('MonoDIS', 'deca_camera_monodis_v1'), ('StreamPETR', 'deca_camera_streampetr_v1')):
    for n, p in (('Released greedy', 'PUB'), ('Kalman', 'KF'), ('Kalman+own boxes', 'KF_PRED'), ('Fast-Poly', 'fastpoly/FP'),
                 ('Poly-MOT', 'published/PM'), ('SimpleTrack', 'published/ST'), ('MCTrack', 'published/MC')):
        SUB['%s / %s' % (n, det)] = R/d/p/'tracking_result.json'
TH = 2.0
def gbin(g): return '1' if g == 1 else '2' if g == 2 else '3+'

if len(sys.argv) == 3 and sys.argv[1] == 'one':
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    S = {'gt': None}; REC = []; FILLED_IDS = set(); GTG = collections.Counter()
    ib = TL.interpolate_tracking_boxes
    def interpolate_tracks(tracks_by_timestamp):          # the devkit loop, verbatim logic, plus records
        tracks_by_id = collections.defaultdict(list); track_timestamps_by_id = collections.defaultdict(list)
        for timestamp, tracking_boxes in tracks_by_timestamp.items():
            for tracking_box in tracking_boxes:
                tracks_by_id[tracking_box.tracking_id].append(tracking_box)
                track_timestamps_by_id[tracking_box.tracking_id].append(timestamp)
        timestamps = tracks_by_timestamp.keys(); allts = sorted(timestamps)
        for timestamp in timestamps:
            for tracking_id, track in tracks_by_id.items():
                if track_timestamps_by_id[tracking_id][0] <= timestamp <= track_timestamps_by_id[tracking_id][-1] and \
                        timestamp not in track_timestamps_by_id[tracking_id]:
                    right_ind = bisect(track_timestamps_by_id[tracking_id], timestamp); left_ind = right_ind - 1
                    rt = track_timestamps_by_id[tracking_id][right_ind]; lt = track_timestamps_by_id[tracking_id][left_ind]
                    rb = tracks_by_id[tracking_id][right_ind]; lb = tracks_by_id[tracking_id][left_ind]
                    right_ratio = float(rt - timestamp) / (rt - lt)
                    box = ib(lb, rb, right_ratio)
                    tracks_by_timestamp[timestamp].append(box)
                    g = bisect(allts, rt - 1) - bisect(allts, lt)        # key frames strictly between lt and rt
                    if S['gt']: GTG[gbin(g)] += 1; continue
                    w = float(timestamp - lt) / (rt - lt)
                    fix = (1 - w)*np.array(lb.translation[:2], float) + w*np.array(rb.translation[:2], float)
                    REC.append((timestamp, box.tracking_name, g, np.array(box.translation[:2], float), fix))
                    FILLED_IDS.add(id(box))
        return tracks_by_timestamp
    TL.interpolate_tracks = interpolate_tracks; oct_ = TL.create_tracks
    def ct(b, nusc, split, gt):
        S['gt'] = bool(gt)
        try: return oct_(b, nusc, split, gt)
        finally: S['gt'] = None
    E.create_tracks = ct
    ev = E.TrackingEval.__new__(E.TrackingEval)
    E.TrackingEval.__init__(ev, config=config_factory('tracking_nips_2019'), result_path=str(SUB[sys.argv[2]]), eval_set='val',
                            output_dir=str(OUT/'tmp'), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    gt_at, orig_at = {}, {}                                 # (timestamp, class) -> xy arrays; timestamps are unique across scenes
    for sc, tr in ev.tracks_gt.items():
        for ts, bx in tr.items():
            for b in bx: gt_at.setdefault((ts, b.tracking_name), []).append(b.translation[:2])
    for sc, tr in ev.tracks_pred.items():
        for ts, bx in tr.items():
            for b in bx:
                if id(b) not in FILLED_IDS: orig_at.setdefault((ts, b.tracking_name), []).append(b.translation[:2])
    gt_at = {k: np.array(v, float) for k, v in gt_at.items()}; orig_at = {k: np.array(v, float) for k, v in orig_at.items()}
    tab = collections.defaultdict(lambda: collections.Counter())
    for ts, c, g, off, fix in REC:
        G = gt_at.get((ts, c)); key = (gbin(g), c)
        tab[key]['n'] += 1
        if G is None: continue
        for tag, p in (('off', off), ('fix', fix)):
            d = np.linalg.norm(G - p, axis=1); j = int(d.argmin())
            if d[j] <= TH:
                tab[key]['near_' + tag] += 1
                O = orig_at.get((ts, c))
                if O is not None and np.linalg.norm(O - G[j], axis=1).min() <= TH: tab[key]['covered_' + tag] += 1
    out = dict(pred={'%s|%s' % k: dict(v) for k, v in tab.items()}, gt_filled_by_gap=dict(GTG),
               pred_filled_total=len(REC))
    print(json.dumps(out)); sys.exit()

res = json.load(open(OUT/'summary.json')) if (OUT/'summary.json').exists() else {}
names = sys.argv[1:] or list(SUB)
for name in names:
    if name in res: continue
    if not SUB[name].exists(): print('MISSING', name, flush=True); continue
    p = subprocess.run(['nice', '-n', '19', sys.executable, '-I', __file__, 'one', name], capture_output=True, text=True)
    if p.returncode: print('FAIL', name, p.stderr[-2000:], flush=True); sys.exit(1)
    o = json.loads(p.stdout.strip().splitlines()[-1]); res[name] = o
    agg = collections.defaultdict(collections.Counter)
    for k, v in o['pred'].items(): agg[k.split('|')[0]].update(v)
    print('%-34s filled %7d | ' % (name, o['pred_filled_total']) + '  '.join(
        'g%s n %d near off %.2f fix %.2f' % (b, agg[b]['n'], agg[b]['near_off']/max(agg[b]['n'], 1), agg[b]['near_fix']/max(agg[b]['n'], 1))
        for b in ('1', '2', '3+')) + ' | GT filled %s' % o['gt_filled_by_gap'], flush=True)
    json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
