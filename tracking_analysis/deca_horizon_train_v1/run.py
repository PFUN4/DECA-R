"""Choose the online horizon H on train scenes (closes the paper's limitation 'H was chosen on the split it is evaluated on').
Pre-registered rule (written 15 Dec 2026, before any train result for H>0 existed):
  * Kalman tracker of deca_second_tracker_v1, unchanged; PCP-MV detections on the 32 train scenes (TRAIN32, as the
    learned linker's threshold), predictions at 0.5 x last score output for at most H frames after a miss.
  * Candidates H in {1, 2, 3}. Chosen H = argmax of official AMOTA (mean over 7 classes, interpolation on) on TRAIN32;
    ties go to the smaller H. The val result of the chosen H is already computed (deca_pred_horizon_v1) and is reported as is.
  * Also evaluated for context only (not part of the choice): H=6 (all predictions, = KF_PRED); H=0 is TRAIN_KF.
Sanity: the untagged run with predictions off must equal deca_second_tracker_v1/TRAIN_KF exactly."""
import sys, os, json
from pathlib import Path
ROOT = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; ST = ROOT/'deca_second_tracker_v1'
src = (ST/'run.py').read_text()
os.environ.setdefault('TRACKING_ROOT', str(ROOT))
pre = src[:src.index('# ------------------------------------------------------------------ 1. linker')]
pre = pre.replace("OUT = _out('deca_second_tracker_v1')", "OUT = Path(%r)" % str(OUT))
exec(pre)                     # imports, constants, evaluate/extract (train split = TRAIN32 via OUT/train32_scenes.json), KFTracker, run_tracker, write, metrics, run_jobs
import shutil; shutil.copy(ST/'train32_scenes.json', OUT/'train32_scenes.json')
ARMS = {'TRAIN_H1': 1, 'TRAIN_H2': 2, 'TRAIN_H3': 3, 'TRAIN_H6': 6}
if not all((OUT/a/'tracking_result.json').exists() for a in ARMS):
    sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
    import trainio
    train_scenes = trainio.load_inputs(ROOT)
    assert [s['name'] for s in train_scenes] == json.load(open(ST/'train32_scenes.json'))
    META = json.load(open(REL/'tracking_result.json'))['meta']
    KEYS = ('sample_token', 'translation', 'size', 'rotation', 'velocity', 'detection_name', 'detection_score')
    tr_frames, tr_dets = [], {}
    for si_, s in enumerate(train_scenes):
        for fi_, f in enumerate(s['frames']):
            tr_frames.append((f['token'], si_, fi_ == 0, f['timestamp']*1e-6)); tr_dets[f['token']] = [{k: r[k] for k in KEYS} for r in f['rows']]
    chk = run_tracker(tr_frames, tr_dets.get, False)
    assert json.loads(json.dumps(chk)) == json.load(open(ST/'TRAIN_KF/tracking_result.json'))['results'], 'H0 != TRAIN_KF'
    print('CHECK: predictions-off run equals deca_second_tracker_v1 TRAIN_KF exactly', flush=True); del chk
    _emit0 = KFTracker._emit
    def _emit_tag(self, t, score):
        o = _emit0(self, t, score); o['_pred'] = bool(t['age']); o['_age'] = t['age']; return o
    KFTracker._emit = _emit_tag
    res = run_tracker(tr_frames, tr_dets.get, True)
    for arm, horizon in ARMS.items():
        out = {tok: [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows if not (r['_pred'] and r['_age'] > horizon)]
               for tok, rows in res.items()}
        write(arm, out, META); print('TRACKS %s boxes %d' % (arm, sum(map(len, out.values()))), flush=True)
    del res
jobs = [('eval %s' % a, ['eval', a, 'train', '1'], OUT/a/'train_I1'/'eval.log', OUT/a/'train_I1'/'metrics_summary.json') for a in ARMS]
run_jobs(jobs, par=int(os.environ.get('PAR', 2)))
M = {a: metrics(OUT/a/'train_I1') for a in ARMS}; M['TRAIN_H0'] = metrics(ST/'TRAIN_KF/train_I1')
for a in ['TRAIN_H0'] + list(ARMS):
    print('TRAIN %-9s mean %.2f  ' % (a, 100*M[a]['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*M[a][c]['amota']) for c in CLASSES), flush=True)
chosen = max((1, 2, 3), key=lambda h: (round(M['TRAIN_H%d' % h]['mean']['amota'], 12), -h))
print('CHOSEN H (TRAIN32 mean AMOTA, I1, ties to smaller H):', chosen, flush=True)
json.dump(dict(rule='argmax_H in {1,2,3} TRAIN32 mean AMOTA (I1), ties to smaller', chosen=chosen,
               train={a: M[a] for a in M}), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
