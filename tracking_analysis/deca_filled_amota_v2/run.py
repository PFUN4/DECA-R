"""E1 + E4 (camera-side scoring; original vs interpolated ground truth). PRE-REGISTERED: committed before its first run,
19 Dec 2026 (DECA-R/report/preregistration_tits_2026-12-19.md). nuScenes devkit 1.1.11, tracking_nips_2019, val.
This is deca_filled_amota_v1/run.py with four additions; its devkit replay, hooks and validation are unchanged:
 (a) SUB adds the 12 camera-only submissions (MonoDIS, StreamPETR x 6 trackers at their authors' settings);
 (b) an arm argument: I1 (official) or I0 (predictions not interpolated, ground truth interpolated as the devkit does);
 (c) the replayed interpolate_tracks also records which GROUND-TRUTH boxes it fills (devkit-interpolated GT);
 (d) at each scored threshold every MATCH / SWITCH event records (prediction filled?, GT filled?), every MISS records
     (GT filled?); per scene and class these are summed with the AMOTA weight of the threshold (rep count / 40).
E1 (I1, camera): v1's quantities Q1-Q4 and H1 exactly as pre-registered in v1, now on the 12 camera submissions.
E4 (I1 and I0, all 21 submissions), pooled over classes, AMOTA-weighted:
 S_ff = share of matched FILLED predictions whose GT box is itself devkit-interpolated;
 S_of = the same share for matched ORIGINAL (tracker-output) predictions;
 H4 (one-sided, stated before running): S_ff > S_of, i.e. the evaluator's filled predictions match disproportionately the
     evaluator's filled ground truth. 95% CI of S_ff - S_of by paired scene bootstrap (B=10,000, seed 20261217);
 descriptive: share of GT boxes that are interpolated; and the change of AMOTA-weighted TP from I0 to I1 split by GT kind.
Controls: every run validated as v1 (AMOTA per class to 1e-12 and best-threshold TP/FP/IDS against the official file of
its arm); on the nine LiDAR submissions, I1 must reproduce v1's summary (n, Q1, Q2, Q3) exactly.
Usage: python -I run.py [I1|I0] [names...]"""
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
for _dn, _D in (('MonoDIS', R/'deca_camera_monodis_v1'), ('StreamPETR', R/'deca_camera_streampetr_v1')):
    SUB.update({'Released greedy / ' + _dn: _D/'PUB', 'Kalman / ' + _dn: _D/'KF', 'Fast-Poly / ' + _dn: _D/'fastpoly/FP',
                'Poly-MOT / ' + _dn: _D/'published/PM', 'MCTrack / ' + _dn: _D/'published/MC', 'SimpleTrack / ' + _dn: _D/'published/ST'})
def offdir(name, arm):          # the official metrics of each arm
    d = SUB[name]
    if arm == 'I1': return d/'val_I1' if (d/'val_I1').exists() else d
    return R/'deca_gapfill_v1/VAL_BASE/val_I0' if name == 'Released greedy / PCP-MV' else d/'val_I0'
TH = 2.0; NT = 40; B = 10000; SEED = 20261217
BINS = [(-1e-9, 0.0, '0'), (0.0, .25, '(0,.25]'), (.25, .5, '(.25,.5]'), (.5, .75, '(.5,.75]'), (.75, 1.0, '(.75,1]')]
def wbin(w):
    for lo, hi, n in BINS:
        if lo < w <= hi: return n

if len(sys.argv) == 4 and sys.argv[1] == 'one':
    ARM = sys.argv[3]; GTF = set()
    import pandas, sklearn.metrics
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E, nuscenes.eval.tracking.algo as A
    from nuscenes.eval.tracking.mot import MOTAccumulatorCustom
    from nuscenes.eval.common.config import config_factory
    S = {'gt': None}; FILLED = {}                         # id(box) -> [class, scene, near]
    ib = TL.interpolate_tracking_boxes
    def interpolate_tracks(tracks_by_timestamp):          # devkit loop, verbatim logic, plus the record of filled pred boxes
        if ARM == 'I0' and not S['gt']: return tracks_by_timestamp       # I0: predictions not interpolated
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
                    elif S['gt']: GTF.add(id(box))
        return tracks_by_timestamp
    TL.interpolate_tracks = interpolate_tracks; oct_ = TL.create_tracks
    def ct(b, nusc, split, gt):
        S['gt'] = bool(gt)
        try: return oct_(b, nusc, split, gt)
        finally: S['gt'] = None
    E.create_tracks = ct

    REC = {'cls': None, 'thr': None}
    EV = collections.defaultdict(lambda: collections.Counter())   # (scene, cls, thr, filled 0/1, type) -> n
    GEV = collections.defaultdict(collections.Counter)             # (scene, cls, thr) -> {(pred filled|-1, gt filled, TP|MISS): n}
    PB = collections.defaultdict(dict)                             # id(filled box) -> {thr: type}
    THR = {}                                                       # cls -> 40 thresholds (devkit order, NaN kept)
    def accumulate_threshold(self, threshold=None):               # verbatim copy of devkit 1.1.11 (renderer removed) + record
        accs = []; scores = []
        for scene_id in self.tracks_gt.keys():
            acc = MOTAccumulatorCustom(); frame_id = 0; fmap = {}; gmap = {}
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
                    fmap[frame_id] = {tt.tracking_id: tt for tt in frame_pred}; gmap[frame_id] = {gg.tracking_id: gg for gg in frame_gt}
                frame_id += 1
            if threshold is not None:                              # --- record (does not touch acc) ---
                ev = acc.events
                if len(ev):
                    ev = ev[ev.Type.isin(['MATCH', 'SWITCH', 'FP'])]
                    for (fid, _), typ, hid in zip(ev.index, ev.Type.values, ev.HId.values):
                        bx = fmap[fid][hid]; f = id(bx) in FILLED
                        EV[(scene_id, self.class_name, threshold, int(f))][str(typ)] += 1
                        if f: PB[id(bx)][threshold] = str(typ); FILLED[id(bx)][1] = scene_id
                    ev2 = acc.events
                    ev2 = ev2[ev2.Type.isin(['MATCH', 'SWITCH', 'MISS'])]
                    for (fid, _), typ, oid, hid in zip(ev2.index, ev2.Type.values, ev2.OId.values, ev2.HId.values):
                        gf = int(id(gmap[fid][oid]) in GTF)
                        pf = -1 if typ == 'MISS' else int(id(fmap[fid][hid]) in FILLED)
                        GEV[(scene_id, self.class_name, threshold)][(pf, gf, 'TP' if typ != 'MISS' else 'MISS')] += 1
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
    gtn = collections.Counter()
    for sc, tr in ev_.tracks_gt.items():
        for ts, bx in tr.items():
            for b in bx: gtn[(sc, b.tracking_name, int(id(b) in GTF))] += 1
    # ---- validation against the official files ----
    # the released PCP-MV evaluation sits in res/ itself, not res/val_I1/ (path fix only; validation unchanged)
    offp = offdir(sys.argv[2], ARM)/'metrics_summary.json'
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
    grows = collections.defaultdict(collections.Counter)            # (scene, cls) -> AMOTA-weighted counts
    for (sc, c, thr), cnt in GEV.items():
        wt = rep.get(c, {}).get(thr, 0.)
        for (pf, gf, kind), n in cnt.items(): grows[(sc, c)]['%s_p%d_g%d' % (kind, pf, gf)] += wt*n
    print(json.dumps(dict(validation=val, rows=rows, gt_rows=[[sc, c, dict(v)] for (sc, c), v in grows.items()],
                          gt_counts=[[sc, c, k, n] for (sc, c, k), n in gtn.items()])))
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

ARM = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('I1', 'I0') else 'I1'
SUMF = OUT/('summary_%s.json' % ARM)
res = json.load(open(SUMF)) if SUMF.exists() else {}
names = [n for n in sys.argv[1:] if n not in ('I1', 'I0')] or list(SUB)
def gstats(gr):
    t = collections.Counter()
    for _, _, v in gr: t.update(v)
    s = lambda a, b: a/b if b else float('nan')
    tp = lambda p, g: t['TP_p%d_g%d' % (p, g)]
    return dict(S_ff=s(tp(1, 1), tp(1, 0) + tp(1, 1)), S_of=s(tp(0, 1), tp(0, 0) + tp(0, 1)),
                tp_gt_interp=tp(0, 1) + tp(1, 1), tp_gt_orig=tp(0, 0) + tp(1, 0), tp_filled=tp(1, 0) + tp(1, 1),
                miss_gt_interp=t['MISS_p-1_g1'], miss_gt_orig=t['MISS_p-1_g0'])
def gboot(gr):
    sc = sorted({x[0] for x in gr}); ix = {s: i for i, s in enumerate(sc)}; A_ = np.zeros((len(sc), 4))
    for s, c, v in gr: A_[ix[s]] += (v.get('TP_p1_g1', 0), v.get('TP_p1_g0', 0), v.get('TP_p0_g1', 0), v.get('TP_p0_g0', 0))
    rng = np.random.default_rng(SEED); d = []
    for _ in range(B):
        a = A_[rng.integers(0, len(sc), len(sc))].sum(0)
        d.append(a[0]/max(a[0] + a[1], 1e-12) - a[2]/max(a[2] + a[3], 1e-12))
    return dict(S_ff_minus_S_of_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_H4=float(np.mean(np.array(d) <= 0)))
for name in names:
    if name in res: continue
    if not (SUB[name]/'tracking_result.json').exists(): print('MISSING', name, flush=True); continue
    p = subprocess.run(['nice', '-n', '19', sys.executable, '-I', __file__, 'one', name, ARM], capture_output=True, text=True)
    if p.returncode: print('FAIL', name, p.stderr[-2000:], flush=True); sys.exit(1)
    o = json.loads(p.stdout.strip().splitlines()[-1]); rows = o['rows']
    okall = all(v['ok'] for v in o['validation'].values())
    gap = abs(sum(x[4] for x in rows) - sum(x[2] for x in rows))      # every scored filled box must carry one event
    if gap > 1e-6: okall = False; print('EVENT/WEIGHT MISMATCH', name, gap, flush=True)
    gr = o['gt_rows']; gtc = collections.Counter()
    for sc_, c_, k_, n_ in o['gt_counts']: gtc[k_] += n_
    out = dict(arm=ARM, gt=dict(stats=gstats(gr), boot=gboot(gr) if ARM == 'I1' else None, n_gt=gtc[0] + gtc[1],
                                share_interpolated=gtc[1]/max(gtc[0] + gtc[1], 1),
                                by_class={c: gstats([x for x in gr if x[1] == c]) for c in sorted({x[1] for x in gr})}),
               validation=o['validation'], validated=okall, pooled=stats(rows), boot=boot(rows) if rows else None,
               by_class={c: stats([x for x in rows if x[1] == c]) for c in sorted({x[1] for x in rows})},
               by_wbin={n: stats([x for x in rows if wbin(x[2]) == n]) for _, _, n in BINS})
    res[name] = out; P_ = out['pooled']; Bt = out['boot']; gs = out['gt']['stats']
    print('%-30s %s GT interpolated %.3f | S_ff %.3f S_of %.3f %s | TP on interp GT %.1f orig %.1f' % (name, ARM, out['gt']['share_interpolated'],
          gs['S_ff'], gs['S_of'], ('[%+.3f,%+.3f] p %.4f' % (*out['gt']['boot']['S_ff_minus_S_of_ci'], out['gt']['boot']['p_H4'])) if out['gt']['boot'] else '',
          gs['tp_gt_interp'], gs['tp_gt_orig']), flush=True)
    if ARM == 'I0': json.dump(res, open(SUMF, 'w'), indent=1); continue
    print('%-30s %s n %6d | scored(w) %.3f | near unw %.3f AMOTA-w %.3f | correct|scored %.3f [%.3f,%.3f] H1 p %.4f | bins %s' % (
        name, 'VALID' if okall else 'FAILED-VALIDATION', P_['n'], P_['Q1'], P_['near_unweighted'], P_['Q3'], P_['Q2'],
        *Bt['Q2_ci'], Bt['p_H1'], ' '.join('%s:%d/%.2f/%.2f' % (k, v['n'], v['near_unweighted'], v['Q2'])
                                          for k, v in out['by_wbin'].items())), flush=True)
    json.dump(res, open(SUMF, 'w'), indent=1)
print('DONE', flush=True)
