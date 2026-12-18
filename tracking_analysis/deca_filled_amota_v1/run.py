"""Why does AMOTA rise when only 7-14% of the evaluator's filled boxes lie within 2 m of a GT object?
Confirmatory analysis, written and committed BEFORE it is run (17 Dec 2026). nuScenes devkit 1.1.11, tracking_nips_2019, val,
interpolation ON (the official setting).

Method. We run the official evaluation unchanged, with two hooks that only record:
 (1) loaders.interpolate_tracks is replayed verbatim (as in deca_filled_fate_v1) and the id() of every filled PREDICTED box is
     kept; each filled box also gets the threshold-free flag 'near' (centre within 2 m of a same-class GT box), as before;
 (2) algo.TrackingEvaluation.accumulate_threshold is a verbatim copy of the devkit function (renderer removed, which is off in
     our evaluations anyway) that additionally keeps, per frame, the map tracking_id -> box. After each scored threshold we read
     the motmetrics events: every MATCH / SWITCH / FP event names its hypothesis, hence its box.
compute_thresholds is wrapped to keep the 40 recall-level thresholds (with NaN for unachieved levels and duplicates), so each
unique threshold carries the weight the devkit gives it in AMOTA (rep count / 40; unachieved levels score 0 and carry no box).

Per filled box b: w_b = share of the 40 AMOTA recall levels at which b is scored (score >= threshold), and its event at each.
Pre-registered quantities (per class and pooled over classes, CenterPoint trackers of Table 'contradiction' first):
 Q1 AMOTA-weighted share of filled boxes that are scored:      sum_b w_b / N_filled
 Q2 AMOTA-weighted correct-location share among scored fills:  sum_{b,t} [MATCH or SWITCH] / sum_{b,t} [scored]   (rep-weighted)
 Q3 AMOTA-weighted near share:                                 sum_b w_b near_b / sum_b w_b      vs unweighted near share
 Q4 by weight bin w in {0, (0,.25], (.25,.5], (.5,.75], (.75,1]}: count of filled boxes, near share, correct share when scored.
Hypotheses (one-sided, stated before running): H1 Q2 > unweighted near share; H2 the near share rises across weight bins
(boxes in low-score tracks are mostly far from any object and mostly unscored). 95% CIs by paired scene bootstrap
(B=10,000, seed 20261217) on the ratios Q2 and Q3 - Q_unweighted; no further tests.
Validation (must pass or the tracker is reported FAILED): AMOTA per class equals the official val_I1 metrics_summary.json
(|diff| <= 1e-12), and at each class's best-MOTA threshold our total MATCH/FP/SWITCH counts equal the official tp/fp/ids.
Not a counterfactual decomposition: removing the filled boxes would change the assignment and the thresholds (that is the
I1 - I0 comparison, already reported). Usage: python -I run.py [names...]"""
import sys, json, collections, subprocess
from bisect import bisect
from pathlib import Path
import numpy as np
R = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(R/'PCP-MV/data/nuscenes')
SUB = {'Poly-MOT / CenterPoint': R/'deca_published_trackers_v1/PM',
       'MCTrack / CenterPoint': R/'deca_published_trackers_v1/MC',
       'Fast-Poly / CenterPoint': R/'deca_fastpoly_v1/FP',
       'Released greedy / CenterPoint': R/'deca_second_detector_v1/PUB',
       'SimpleTrack / CenterPoint': R/'deca_published_trackers_v1/ST',
       '3DMOTFormer / CenterPoint': R/'deca_3dmotformer_v1/analysis/MF',
       'Kalman / CenterPoint': R/'deca_second_detector_v1/KF',
       'Released greedy / PCP-MV': R/'PCP-MV/tools/nusc_tracking/res',
       'Kalman / PCP-MV': R/'deca_second_tracker_v1/KF'}
TH = 2.0; NT = 40; B = 10000; SEED = 20261217
BINS = [(-1e-9, 0.0, '0'), (0.0, .25, '(0,.25]'), (.25, .5, '(.25,.5]'), (.5, .75, '(.5,.75]'), (.75, 1.0, '(.75,1]')]
def wbin(w):
    for lo, hi, n in BINS:
        if lo < w <= hi: return n

if len(sys.argv) == 3 and sys.argv[1] == 'one':
    import pandas, sklearn.metrics
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E, nuscenes.eval.tracking.algo as A
    from nuscenes.eval.tracking.mot import MOTAccumulatorCustom
    from nuscenes.eval.common.config import config_factory
    S = {'gt': None}; FILLED = {}                         # id(box) -> [class, scene, near]
    ib = TL.interpolate_tracking_boxes
    def interpolate_tracks(tracks_by_timestamp):          # devkit loop, verbatim logic, plus the record of filled pred boxes
        tracks_by_id = collections.defaultdict(list); track_timestamps_by_id = collections.defaultdict(list)
        for timestamp, tracking_boxes in tracks_by_timestamp.items():
            for tracking_box in tracking_boxes:
                tracks_by_id[tracking_box.tracking_id].append(tracking_box)
                track_timestamps_by_id[tracking_box.tracking_id].append(timestamp)
        timestamps = tracks_by_timestamp.keys()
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
                    if not S['gt']: FILLED[id(box)] = [box.tracking_name, None, False]
        return tracks_by_timestamp
    TL.interpolate_tracks = interpolate_tracks; oct_ = TL.create_tracks
    def ct(b, nusc, split, gt):
        S['gt'] = bool(gt)
        try: return oct_(b, nusc, split, gt)
        finally: S['gt'] = None
    E.create_tracks = ct

    REC = {'cls': None, 'thr': None}
    EV = collections.defaultdict(lambda: collections.Counter())   # (scene, cls, thr, filled 0/1, type) -> n
    PB = collections.defaultdict(dict)                             # id(filled box) -> {thr: type}
    THR = {}                                                       # cls -> 40 thresholds (devkit order, NaN kept)
    def accumulate_threshold(self, threshold=None):               # verbatim copy of devkit 1.1.11 (renderer removed) + record
        accs = []; scores = []
        for scene_id in self.tracks_gt.keys():
            acc = MOTAccumulatorCustom(); frame_id = 0; fmap = {}
            scene_tracks_gt = self.tracks_gt[scene_id]; scene_tracks_pred = self.tracks_pred[scene_id]
            for timestamp in scene_tracks_gt.keys():
                frame_gt = scene_tracks_gt[timestamp]; frame_pred = scene_tracks_pred[timestamp]
                frame_gt = [f for f in frame_gt if f.tracking_name == self.class_name]
                frame_pred = [f for f in frame_pred if f.tracking_name == self.class_name]
                if threshold is not None:
                    frame_pred = [f for f in frame_pred if f.tracking_score >= threshold]
                gt_ids = [gg.tracking_id for gg in frame_gt]; pred_ids = [tt.tracking_id for tt in frame_pred]
                if len(gt_ids) == 0 and len(pred_ids) == 0:
                    continue
                assert self.dist_fcn.__name__ == 'center_distance'
                if len(frame_gt) == 0 or len(frame_pred) == 0:
                    distances = np.ones((0, 0))
                else:
                    gt_boxes = np.array([b.translation[:2] for b in frame_gt])
                    pred_boxes = np.array([b.translation[:2] for b in frame_pred])
                    distances = sklearn.metrics.pairwise.euclidean_distances(gt_boxes, pred_boxes)
                assert len(distances) == 0 or not np.all(np.isnan(distances))
                distances[distances >= self.dist_th_tp] = np.nan
                acc.update(gt_ids, pred_ids, distances, frameid=frame_id)
                if threshold is None:
                    events = acc.events.loc[frame_id]
                    matches = events[events.Type == 'MATCH']
                    match_ids = matches.HId.values
                    match_scores = [tt.tracking_score for tt in frame_pred if tt.tracking_id in match_ids]
                    scores.extend(match_scores)
                else:
                    fmap[frame_id] = {tt.tracking_id: tt for tt in frame_pred}
                frame_id += 1
            if threshold is not None:                              # --- record (does not touch acc) ---
                ev = acc.events
                if len(ev):
                    ev = ev[ev.Type.isin(['MATCH', 'SWITCH', 'FP'])]
                    for (fid, _), typ, hid in zip(ev.index, ev.Type.values, ev.HId.values):
                        bx = fmap[fid][hid]; f = id(bx) in FILLED
                        EV[(scene_id, self.class_name, threshold, int(f))][str(typ)] += 1
                        if f: PB[id(bx)][threshold] = str(typ); FILLED[id(bx)][1] = scene_id
            accs.append(acc)
        acc_merged = MOTAccumulatorCustom.merge_event_dataframes(accs)
        return acc_merged, scores
    A.TrackingEvaluation.accumulate_threshold = accumulate_threshold
    oth = A.TrackingEvaluation.compute_thresholds
    def compute_thresholds(self, gt_box_count):
        t, r = oth(self, gt_box_count); THR[self.class_name] = list(t); return t, r
    A.TrackingEvaluation.compute_thresholds = compute_thresholds
    MD = {}; oacc = A.TrackingEvaluation.accumulate
    def accumulate(self):
        md = oacc(self); MD[self.class_name] = md; return md
    A.TrackingEvaluation.accumulate = accumulate

    d = SUB[sys.argv[2]]
    ev_ = E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(d/'tracking_result.json'), eval_set='val',
                         output_dir=str(OUT/'tmp'), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    gt_at = {}
    for sc, tr in ev_.tracks_gt.items():
        for ts, bx in tr.items():
            for b in bx: gt_at.setdefault((ts, b.tracking_name), []).append(b.translation[:2])
    gt_at = {k: np.array(v, float) for k, v in gt_at.items()}
    BOX = {}
    for sc, tr in ev_.tracks_pred.items():
        for ts, bx in tr.items():
            for b in bx:
                if id(b) in FILLED:
                    G = gt_at.get((ts, b.tracking_name)); FILLED[id(b)][1] = sc
                    FILLED[id(b)][2] = bool(G is not None and np.linalg.norm(G - np.array(b.translation[:2]), axis=1).min() <= TH)
                    BOX[id(b)] = b
    metrics, _ = ev_.evaluate()
    # ---- validation against the official files ----
    # the released PCP-MV evaluation sits in res/ itself, not res/val_I1/ (path fix only; validation unchanged)
    offp = d/'val_I1'/'metrics_summary.json'
    offp = offp if offp.exists() else d/'metrics_summary.json'
    off = json.load(open(offp))['label_metrics']; val = {}
    for c, md in MD.items():
        a = metrics.label_metrics['amota'][c]; da = abs(a - off['amota'][c])
        bi = int(np.nanargmax(md.mota)) if not np.all(np.isnan(md.mota)) else None
        cnt = collections.Counter()
        if bi is not None:
            for k, v in EV.items():
                if k[1] == c and k[2] == md.confidence[bi]: cnt.update(v)
        ok = da <= 1e-12 and (bi is None or (cnt['MATCH'] == off['tp'][c] and cnt['FP'] == off['fp'][c] and cnt['SWITCH'] == off['ids'][c]))
        val[c] = dict(amota_absdiff=da, best_counts=[cnt['MATCH'], cnt['FP'], cnt['SWITCH']],
                      official=[off['tp'][c], off['fp'][c], off['ids'][c]], ok=bool(ok))
    # ---- per filled box: weight and events ----
    rep = {}                                                        # cls -> {thr: weight}
    for c, t in THR.items():
        v = [x for x in t if not np.isnan(x)]
        rep[c] = {x: v.count(x)/NT for x in set(v)}
    rows = []                                                       # scene, cls, w, near, scored_w, correct_w
    for i, (c, sc, near) in FILLED.items():
        b = BOX.get(i); W = rep.get(c, {})
        if b is None: continue
        w = sum(wt for x, wt in W.items() if b.tracking_score >= x)
        ev = PB.get(i, {})
        cw = sum(W[x] for x, typ in ev.items() if typ in ('MATCH', 'SWITCH'))
        sw = sum(W[x] for x in ev)              # == w: every scored pred box yields exactly one MATCH/SWITCH/FP event
        rows.append((sc, c, w, int(near), sw, cw))
    print(json.dumps(dict(validation=val, rows=rows)))
    sys.exit()

# ---------------- driver ----------------
def stats(r):
    n = len(r); w = sum(x[2] for x in r); near = sum(x[3] for x in r)
    sw = sum(x[4] for x in r); cw = sum(x[5] for x in r); nw = sum(x[2]*x[3] for x in r)
    return dict(n=n, Q1=w/max(n, 1), Q2=cw/sw if sw else float('nan'), Q3=nw/w if w else float('nan'),
                near_unweighted=near/max(n, 1))
def boot(rows):
    sc = sorted({x[0] for x in rows}); ix = {s: i for i, s in enumerate(sc)}
    A_ = np.zeros((len(sc), 5))                                     # per scene: n, near, w, sw, cw, plus w*near
    WN = np.zeros(len(sc))
    for s, c, w, near, sw, cw in rows:
        k = ix[s]; A_[k] += (1, near, w, sw, cw); WN[k] += w*near
    rng = np.random.default_rng(SEED); q2 = []; d3 = []; d2 = []
    for _ in range(B):
        k = rng.integers(0, len(sc), len(sc)); a = A_[k].sum(0); wn = WN[k].sum()
        q2.append(a[4]/a[3]); d2.append(a[4]/a[3] - a[1]/a[0]); d3.append(wn/a[2] - a[1]/a[0])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(Q2_ci=ci(q2), Q2_minus_near_ci=ci(d2), Q3_minus_near_ci=ci(d3),
                p_H1=float(np.mean(np.array(d2) <= 0)))

res = json.load(open(OUT/'summary.json')) if (OUT/'summary.json').exists() else {}
names = sys.argv[1:] or list(SUB)
for name in names:
    if name in res: continue
    if not (SUB[name]/'tracking_result.json').exists(): print('MISSING', name, flush=True); continue
    p = subprocess.run(['nice', '-n', '19', sys.executable, '-I', __file__, 'one', name], capture_output=True, text=True)
    if p.returncode: print('FAIL', name, p.stderr[-2000:], flush=True); sys.exit(1)
    o = json.loads(p.stdout.strip().splitlines()[-1]); rows = o['rows']
    okall = all(v['ok'] for v in o['validation'].values())
    gap = abs(sum(x[4] for x in rows) - sum(x[2] for x in rows))      # every scored filled box must carry one event
    if gap > 1e-6: okall = False; print('EVENT/WEIGHT MISMATCH', name, gap, flush=True)
    out = dict(validation=o['validation'], validated=okall, pooled=stats(rows), boot=boot(rows),
               by_class={c: stats([x for x in rows if x[1] == c]) for c in sorted({x[1] for x in rows})},
               by_wbin={n: stats([x for x in rows if wbin(x[2]) == n]) for _, _, n in BINS})
    res[name] = out; P_ = out['pooled']; Bt = out['boot']
    print('%-30s %s n %6d | scored(w) %.3f | near unw %.3f AMOTA-w %.3f | correct|scored %.3f [%.3f,%.3f] H1 p %.4f | bins %s' % (
        name, 'VALID' if okall else 'FAILED-VALIDATION', P_['n'], P_['Q1'], P_['near_unweighted'], P_['Q3'], P_['Q2'],
        *Bt['Q2_ci'], Bt['p_H1'], ' '.join('%s:%d/%.2f/%.2f' % (k, v['n'], v['near_unweighted'], v['Q2'])
                                          for k, v in out['by_wbin'].items())), flush=True)
    json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
