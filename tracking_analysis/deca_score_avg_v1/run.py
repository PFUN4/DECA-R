"""#10. The evaluator's other step: per-track score averaging. PRE-REGISTERED (committed before its first run, 19 Dec 2026;
DECA-R/report/preregistration_tits_2026-12-19.md, addendum).
devkit 1.1.11 loaders.create_tracks replaces every predicted box's score by its track's mean score, before interpolation.
A0 = that block removed and nothing else: create_tracks is rebuilt from the devkit's own source with exactly the block
between '# Replace box scores with track score' and '# Interpolate GT and predicted tracks.' deleted (asserted unique).
Arms per submission (the 9 LiDAR submissions of deca_interp_fix_v1): A0I1 (averaging off, interpolation on) and A0I0
(both off; predictions only; GT is built as usual in every arm). Existing official arms: A1I1 = I1, A1I0 = I0.
Harness control: arm A1I1r runs this script's wrapper with averaging ON for 'PUB_CP' and must equal the official I1 metrics
to 1e-12 per class, or every result is reported FAILED.
Reported (mean of 7 classes, AMOTA points, exact devkit point estimates; NO intervals: with averaging off every box has its
own score, ~50x more distinct thresholds per scene than tracks, so the per-scene bootstrap extraction is not feasible):
  averaging effect   A1I1 - A0I1 (interp on) and A1I0 - A0I0 (interp off)
  interpolation gain A0I1 - A0I0 (averaging off), against the official A1I1 - A1I0
  both steps         A1I1 - A0I0 (the combination Dimitrievski et al. disabled), and the interaction
Pre-stated check (descriptive, N of M): for the 6 submissions whose official interpolation gain is significant, the gain
with averaging off has the same sign. Usage: python -I run.py"""
import sys, json, subprocess, inspect, threading, os
from pathlib import Path
F = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(F/'PCP-MV/data/nuscenes')
CL = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
_b = (F/'deca_interp_fix_v1/boot_c.py').read_text(); g = {'__file__': str(F/'deca_interp_fix_v1/boot_c.py')}
exec(_b[:_b.index('_v2 = (F/')], g); OFF = g['OFF']          # name: (result json, I1 table, I1 dir, I0 table, I0 dir)
SIG6 = ['PUB_PCP', 'KF_PCP', 'FP_CP', 'PUB_CP', 'PM_CP', 'MC_CP']   # official gain interval excludes 0 (stage C)
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    import numpy as np
    import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
    from nuscenes.eval.common.config import config_factory
    name, arm = sys.argv[2], sys.argv[3]
    src = inspect.getsource(TL.create_tracks)
    a, b = '    # Replace box scores with track score', '    # Interpolate GT and predicted tracks.'
    assert src.count(a) == 1 and src.count(b) == 1
    noavg = src[:src.index(a)] + src[src.index(b):]
    ns = dict(vars(TL)); exec(noavg, ns); create_noavg = ns['create_tracks']
    base = TL.create_tracks if arm == 'A1I1r' else create_noavg
    def ct(all_boxes, nusc, eval_split, gt):
        if gt or arm.endswith('I1') or arm == 'A1I1r': return base(all_boxes, nusc, eval_split, gt)
        keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t; ns['interpolate_tracks'] = TL.interpolate_tracks
        try: return base(all_boxes, nusc, eval_split, gt)
        finally: TL.interpolate_tracks = keep; ns['interpolate_tracks'] = keep
    E.create_tracks = ct
    od = OUT/name/('val_' + arm); od.mkdir(parents=True, exist_ok=True)
    E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(OFF[name][0]), eval_set='val', output_dir=str(od),
                   verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main(render_curves=False)
    sys.exit()
jobs = [('PUB_CP', 'A1I1r')] + [(n, a) for n in OFF for a in ('A0I1', 'A0I0')]
def work(q):
    while q:
        n, a = q.pop(0); od = OUT/n/('val_' + a)
        if (od/'metrics_summary.json').exists(): continue
        od.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(['nice', '-n', '19', sys.executable, '-I', __file__, 'eval', n, a], stdout=open(od/'eval.log', 'w'), stderr=subprocess.STDOUT)
        print('JOB', n, a, 'exit', p.returncode, flush=True)
q = list(jobs); T = [threading.Thread(target=work, args=(q,)) for _ in range(int(os.environ.get('PAR', '2')))]
[t.start() for t in T]; [t.join() for t in T]
def am(d): return json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']['amota']
def mean(x): return 100*sum(x[c] for c in CL)/7
r_ = am(OUT/'PUB_CP'/'val_A1I1r'); o_ = am(OFF['PUB_CP'][2]); dmax = max(abs(r_[c] - o_[c]) for c in CL)
ok = dmax <= 1e-12; print('HARNESS A1I1r vs official I1 (PUB_CP): max |diff| %.2e  %s' % (dmax, 'OK' if ok else 'FAILED'), flush=True)
res = dict(harness_ok=ok, harness_maxdiff=dmax, sub={})
for n in OFF:
    A1I1, A1I0 = mean(am(OFF[n][2])), mean(am(OFF[n][4])); A0I1, A0I0 = mean(am(OUT/n/'val_A0I1')), mean(am(OUT/n/'val_A0I0'))
    r = dict(A1I1=A1I1, A1I0=A1I0, A0I1=A0I1, A0I0=A0I0, avg_on=A1I1 - A0I1, avg_off=A1I0 - A0I0, gain_official=A1I1 - A1I0,
             gain_noavg=A0I1 - A0I0, both=A1I1 - A0I0, interaction=(A1I1 - A1I0) - (A0I1 - A0I0))
    res['sub'][n] = r
    print('%-8s avg effect (interp on) %+.2f (off) %+.2f | interp gain official %+.2f, averaging off %+.2f | both steps %+.2f | interaction %+.2f' % (
        n, r['avg_on'], r['avg_off'], r['gain_official'], r['gain_noavg'], r['both'], r['interaction']), flush=True)
same = sum((res['sub'][n]['gain_noavg'] > 0) == (res['sub'][n]['gain_official'] > 0) for n in SIG6)
res['sign_check'] = '%d of %d' % (same, len(SIG6))
print('SIGN CHECK: %d of %d significant official gains keep their sign with averaging off%s' % (same, len(SIG6), '' if ok else '  (HARNESS FAILED)'), flush=True)
json.dump(res, open(OUT/'summary.json', 'w'), indent=1); print('DONE', flush=True)
