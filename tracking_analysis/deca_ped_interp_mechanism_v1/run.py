"""Where does the fragment linker's reach gain come from? (NOTES.md section 15; step 1 of the publication plan.)
The nuScenes tracking devkit, when it builds predicted tracks, (a) replaces every box score by the mean score of its
track, then (b) linearly interpolates a box into every frame a track skips. Joining two fragments therefore changes
three things at once: identities, the score of every box in the joined track (score averaging), and new boxes in the
gap (interpolation). This experiment switches (a) and (b) for predictions, keeping the devkit otherwise unchanged
(GT is built exactly as the devkit does, interpolation included).
Pred options:  S = L (devkit: mean over the linked track) or F (mean over the original BASE fragment);
               I = 1 (devkit interpolation) or 0 (no interpolation of predictions).
Arms: BASE_I1 (= official BASE, validates the patch), BASE_I0, LINK_L_I1 (= official linker, validates),
      LINK_L_I0, LINK_F_I1, LINK_F_I0. Linker = deca_ped_fragment_linker_v1/G6_D1 (same boxes and scores as BASE,
      only tracking_id changed; checked box for box). Subsets: full val and odd (held-out) scenes.
Per eval it also records, at no score threshold: event counts (MATCH, SWITCH, MISS, FP), the number of interpolated
pedestrian boxes, how many lie within 2 m of a GT pedestrian, and how many of those cover a GT pedestrian that no
original (non-interpolated) prediction is within 2 m of ("covers a miss").
Usage: run.py  -> whole experiment;  run.py eval ARM SUBSET -> one devkit eval."""
import json, sys, subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import os, sys
from pathlib import Path
def _root():
    """Work folder holding PCP-MV/ (code, data/nuscenes, tools/nusc_tracking/res) and the experiment folders, whose
    outputs other experiments read. Set with --root PATH (or $TRACKING_ROOT); child processes inherit it. Default: the
    folder two levels above this script, if it holds PCP-MV/ (the original layout)."""
    if '--root' in sys.argv:
        i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    r = os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]
    r = Path(r).resolve()
    if not (r/'PCP-MV').is_dir(): sys.exit('pass --root PATH: the folder that contains PCP-MV/ (got %s)' % r)
    os.environ['TRACKING_ROOT'] = str(r)
    return r
def _out(name):
    p = _root()/name; p.mkdir(parents=True, exist_ok=True); return p
ROOT = _root(); OUT = _out('deca_ped_interp_mechanism_v1')
DATA = str(ROOT/'PCP-MV/data/nuscenes')
BASE_RES = ROOT/'deca_ped_tracking_ceiling_v1/BASE/tracking_result.json'
LINK_RES = ROOT/'deca_ped_fragment_linker_v1/G6_D1/tracking_result.json'
ARMS = {'BASE_I1': ('BASE', 'L', 1), 'BASE_I0': ('BASE', 'L', 0), 'LINK_L_I1': ('LINK', 'L', 1),
        'LINK_L_I0': ('LINK', 'L', 0), 'LINK_F_I1': ('LINK', 'F', 1), 'LINK_F_I0': ('LINK', 'F', 0)}
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
scene_of, sid = {}, -1
for f in frames:
    if f['first']: sid += 1
    scene_of[f['token']] = sid

INTERP = set()          # id() of interpolated prediction boxes
def make_create_tracks(score_mode, interp):
    import nuscenes.eval.tracking.loaders as L
    orig = L.create_tracks
    def create_tracks(all_boxes, nusc, eval_split, gt):
        if gt: return orig(all_boxes, nusc, eval_split, gt)
        real_interp = L.interpolate_tracks
        L.interpolate_tracks = lambda t: t                 # build without score averaging / interpolation, then redo
        # orig() averages scores by tracking_id ("linked|base"), which is the base fragment: undo by re-doing below.
        tracks = orig(all_boxes, nusc, eval_split, gt)
        L.interpolate_tracks = real_interp
        # orig() already set each box's score to the mean over its full id "linked|base" == the BASE fragment.
        for st, tr in tracks.items():
            if score_mode == 'L':
                sc = defaultdict(list)
                for boxes in tr.values():
                    for b in boxes: sc[b.tracking_id.split('|')[0]].append(b.tracking_score)
                # fragment means weighted by fragment length == mean over all boxes of the linked track
            for boxes in tr.values():
                for b in boxes:
                    b.tracking_id = b.tracking_id.split('|')[0]
            if score_mode == 'L':
                m = {k: float(np.mean(v)) for k, v in sc.items()}
                for boxes in tr.values():
                    for b in boxes: b.tracking_score = m[b.tracking_id]
            if interp:
                before = {k: set(map(id, v)) for k, v in tr.items()}
                tracks[st] = L.interpolate_tracks(tr)
                for k, v in tracks[st].items():
                    for b in v:
                        if id(b) not in before.get(k, ()): INTERP.add(id(b))
            tracks[st] = defaultdict(list, sorted(tracks[st].items(), key=lambda kv: kv[0]))
        return tracks
    return create_tracks

def evaluate(arm, subset):
    import nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.algo import TrackingEvaluation
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    _, smode, interp = ARMS[arm]
    E.create_tracks = make_create_tracks(smode, interp)
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    outdir = OUT/arm/subset; outdir.mkdir(parents=True, exist_ok=True)
    ev = E.TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val',
                        output_dir=str(outdir), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    if subset != 'all':
        want = 0 if subset == 'even' else 1
        def idx(scene_tracks):
            for boxes in list(scene_tracks.values()):
                for b in boxes:
                    if b.sample_token in scene_of: return scene_of[b.sample_token]
            return None
        keep = set()
        for st in set(ev.tracks_gt) | set(ev.tracks_pred):
            i = idx(ev.tracks_gt[st]) if st in ev.tracks_gt else None
            if i is None and st in ev.tracks_pred: i = idx(ev.tracks_pred[st])
            if i is not None and i % 2 == want: keep.add(st)
        ev.tracks_gt = {k: v for k, v in ev.tracks_gt.items() if k in keep}
        ev.tracks_pred = {k: v for k, v in ev.tracks_pred.items() if k in keep}
        print('SUBSET', subset, 'scenes', len(keep), flush=True)
    # ---- box-level counts at no threshold
    n_int = near = cover = 0
    for st, tr in ev.tracks_pred.items():
        for ts, boxes in tr.items():
            ped = [b for b in boxes if b.tracking_name == 'pedestrian']
            ints = [b for b in ped if id(b) in INTERP]; orig_ = [b for b in ped if id(b) not in INTERP]
            n_int += len(ints)
            g = [b for b in ev.tracks_gt.get(st, {}).get(ts, []) if b.tracking_name == 'pedestrian']
            if not ints or not g: continue
            G = np.array([b.translation[:2] for b in g])
            DI = np.linalg.norm(np.array([b.translation[:2] for b in ints])[:, None] - G[None], axis=2)
            near += int((DI.min(1) < 2.).sum())
            missed = np.ones(len(g), bool) if not orig_ else \
                np.linalg.norm(np.array([b.translation[:2] for b in orig_])[:, None] - G[None], axis=2).min(0) >= 2.
            cover += int(((DI < 2.) & missed[None]).any(0).sum())
    te = TrackingEvaluation(ev.tracks_gt, ev.tracks_pred, 'pedestrian', cfg.dist_fcn_callable, cfg.dist_th_tp,
                            cfg.min_recall, num_thresholds=TrackingMetricData.nelem, metric_worst=cfg.metric_worst,
                            verbose=False, output_dir=str(outdir), render_classes=[])
    acc, _ = te.accumulate_threshold(None)
    ev_counts = {k: int(v) for k, v in acc['Type'].value_counts().items()}
    gtn = sum(1 for tr in ev.tracks_gt.values() for bs in tr.values() for b in bs if b.tracking_name == 'pedestrian')
    json.dump(dict(interp_boxes=n_int, interp_near_gt=near, interp_cover_miss=cover, events_no_threshold=ev_counts,
                   gt_boxes=gtn), open(outdir/'boxes.json', 'w'), indent=1)
    print('BOXES', n_int, near, cover, ev_counts, flush=True)
    ev.main(render_curves=False)
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3]); sys.exit()

def run_evals(jobs, par=4):
    pending, live, codes = list(jobs), [], {}
    while pending or live:
        while pending and len(live) < par:
            a, s = pending.pop(0); (OUT/a/s).mkdir(parents=True, exist_ok=True)
            if (OUT/a/s/'metrics_summary.json').exists() and (OUT/a/s/'boxes.json').exists(): continue   # resume
            live.append(((a, s), subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a, s],
                         stdout=open(OUT/a/s/'eval.log', 'w'), stderr=subprocess.STDOUT)))
        if not live: continue
        live[0][1].wait(); codes[live[0][0]] = live[0][1].returncode; live.pop(0)
    bad = {k: c for k, c in codes.items() if c != 0}
    assert not bad, 'evaluation failed: %s' % bad
def metrics(a, s):
    d = OUT/a/s
    m = json.load(open(d/'metrics_summary.json'))['label_metrics']
    mo = np.array(json.load(open(d/'metrics_details.json'))['pedestrian']['motar'], float)
    r = {k: m[k]['pedestrian'] for k in ['amota', 'recall', 'motar', 'ids', 'tp', 'fp', 'fn']}
    r['levels'] = int((~np.isnan(mo)).sum()); r['quality'] = float(np.nanmean(mo))
    r.update(json.load(open(d/'boxes.json'))); return r

# ---- arm files: tracking_id = "linked|base" so the patched loader can score by either
base = json.load(open(BASE_RES)); link = json.load(open(LINK_RES))
for arm, (src, _, _) in ARMS.items():
    res = {}
    for t, rows in base['results'].items():
        lrows = (link if src == 'LINK' else base)['results'][t]
        res[t] = [dict(r, tracking_id='%s|%s' % (lr['tracking_id'], r['tracking_id'])) for r, lr in zip(rows, lrows)]
    (OUT/arm).mkdir(exist_ok=True)
    json.dump(dict(results=res, meta=base['meta']), open(OUT/arm/'tracking_result.json', 'w'))

jobs = [(a, 'all') for a in ARMS] + [(a, 'odd') for a in ARMS if a not in ('BASE_I1', 'LINK_L_I1')]
run_evals(jobs)
def official(d): return {k: v['pedestrian'] for k, v in json.load(open(d/'metrics_summary.json'))['label_metrics'].items()}
OFF = {('BASE_I1', 'all'): official(ROOT/'deca_ped_tracking_ceiling_v1/BASE'),
       ('LINK_L_I1', 'all'): official(ROOT/'deca_ped_fragment_linker_v1/G6_D1/all')}
res = {s: {a: metrics(a, s) for a in ARMS if (OUT/a/s/'metrics_summary.json').exists()} for s in ('all', 'odd')}
for (a, s), v in OFF.items():
    print('VALIDATE %s %s official %.7f patched %.7f  tp/fp/ids %s vs %s' % (a, s, v['amota'], res[s][a]['amota'],
          [v[k] for k in ('tp', 'fp', 'ids')], [res[s][a][k] for k in ('tp', 'fp', 'ids')]), flush=True)
    # The patched loader averages fragment means instead of raw scores: identical in exact arithmetic, but float
    # rounding moves the 40 recall thresholds by ~1e-12 and AMOTA by ~1e-5. Counts must match exactly.
    assert abs(v['amota'] - res[s][a]['amota']) < 1e-4 and all(v[k] == res[s][a][k] for k in ('tp', 'fp', 'ids')), \
        'patched loader does not reproduce the devkit'
# held-out reference values for the two validation arms come from the linker experiment's odd evals
for a, d in (('BASE_I1', ROOT/'deca_ped_fragment_linker_v1/BASE/odd'), ('LINK_L_I1', ROOT/'deca_ped_fragment_linker_v1/G6_D1/odd')):
    m = json.load(open(d/'metrics_summary.json'))['label_metrics']
    mo = np.array(json.load(open(d/'metrics_details.json'))['pedestrian']['motar'], float)
    res['odd'][a] = {k: m[k]['pedestrian'] for k in ['amota', 'recall', 'motar', 'ids', 'tp', 'fp', 'fn']}
    res['odd'][a].update(levels=int((~np.isnan(mo)).sum()), quality=float(np.nanmean(mo)))
for s in ('all', 'odd'):
    for a in ARMS:
        r = res[s][a]
        print('%-3s %-10s AMOTA %.4f levels %2d quality %.4f IDs %5d' % (s, a, r['amota'], r['levels'], r['quality'], r['ids']),
              ' interp', r.get('interp_boxes'), 'near', r.get('interp_near_gt'), 'cover', r.get('interp_cover_miss'),
              r.get('events_no_threshold', ''), flush=True)
json.dump(res, open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
