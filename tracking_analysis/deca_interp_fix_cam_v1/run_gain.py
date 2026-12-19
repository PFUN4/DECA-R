"""E3 (19 Dec 2026, PRE-REGISTERED, committed before its first run; DECA-R/report/preregistration_tits_2026-12-19.md):
the corrected-weight analysis of deca_interp_fix_v1, unchanged except that SUB/OFF list the 12 camera-only submissions.
Original description follows.
Gap-fill gain under a correctly weighted evaluator.
Official gain: I1 - I0 (I0 = predictions not interpolated, GT interpolated as the devkit does, with mirrored weights).
Corrected gain: I1c - I0c, where I0c = predictions not interpolated, GT interpolated with the corrected weight (1 - rho).
Each submission also gets I0r, a re-run of the official I0 through this script's wrappers with no correction:
it must equal I1 - (official I1 - I0) where an official I0 exists (harness control, compared at the end)."""
import sys, json, subprocess, threading
from pathlib import Path
OUT = Path(__file__).resolve().parent
__file__ = str(OUT/'run.py')
exec(open(OUT/'run.py').read().split("if len(sys.argv) == 3 and sys.argv[1] == 'eval':")[0])
__file__ = str(OUT/'run_gain.py')
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    name, side = sys.argv[2], sys.argv[3]; oib = TL.interpolate_tracking_boxes; oct_ = TL.create_tracks
    def ct(all_boxes, nusc, eval_split, gt):
        if gt:
            if side == 'I0c': TL.interpolate_tracking_boxes = lambda l, r, rr: oib(l, r, 1.0 - rr)
            try: return oct_(all_boxes, nusc, eval_split, gt)
            finally: TL.interpolate_tracking_boxes = oib
        keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t      # predictions: no interpolation
        try: return oct_(all_boxes, nusc, eval_split, gt)
        finally: TL.interpolate_tracks = keep
    E.create_tracks = ct
    od = OUT/name/('val_' + side); od.mkdir(parents=True, exist_ok=True)
    E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(SUB[name][0]), eval_set='val',
                   output_dir=str(od), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main(render_curves=False)
    sys.exit()
CL = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
jobs = [(n, s) for n in SUB for s in ('I0c', 'I0r')]
def work(q):
    while q:
        n, s = q.pop(0); od = OUT/n/('val_' + s)
        if (od/'metrics_summary.json').exists(): continue
        od.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['nice', '-n', '19', sys.executable, __file__, 'eval', n, s], stdout=open(od/'eval.log', 'w'), stderr=subprocess.STDOUT)
        print('JOB', n, s, 'exit', p.returncode, flush=True)
q = list(jobs); T = [threading.Thread(target=work, args=(q,)) for _ in range(int(__import__('os').environ.get('PAR', '2')))]
[t.start() for t in T]; [t.join() for t in T]
def am(p): return json.load(open(p))['label_metrics']['amota']
def mean(d): return 100*sum(d[c] for c in CL)/7
res = {}; bad = []
for n in SUB:
    I1 = am(SUB[n][1]/'metrics_summary.json'); I1c = am(OUT/n/'val_I1c'/'metrics_summary.json')
    I0c = am(OUT/n/'val_I0c'/'metrics_summary.json'); I0r = am(OUT/n/'val_I0r'/'metrics_summary.json')
    off = SUB[n][1].parent/'val_I0'/'metrics_summary.json'
    if off.exists():
        d = max(abs(am(off)[c] - I0r[c]) for c in CL)
        if d > 1e-9: bad.append((n, d))
    res[n] = dict(official=mean(I1) - mean(I0r), corrected=mean(I1c) - mean(I0c),
                  official_ped=100*(I1['pedestrian'] - I0r['pedestrian']), corrected_ped=100*(I1c['pedestrian'] - I0c['pedestrian']),
                  I0_harness_checked=off.exists())
    print('%-8s gain official %+.3f  corrected %+.3f  (ped %+.2f -> %+.2f)  I0 check %s' % (n, res[n]['official'], res[n]['corrected'],
          res[n]['official_ped'], res[n]['corrected_ped'], 'yes' if off.exists() else 'no official I0'), flush=True)
json.dump(res, open(OUT/'summary_gain.json', 'w'), indent=1)
assert not bad, 'harness control failed: I0r differs from official I0: %s' % bad
print('HARNESS CONTROL OK: I0r equals the official I0 wherever one exists'); print('DONE', flush=True)
