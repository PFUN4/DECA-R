"""Second tracker for the interpolation-off check (NOTES.md section 21).
Sections 15-19 used the released PCP-MV tracker (CenterPoint-style greedy, max_age 3) only. This runs a structurally
different tracker on the same PCP-MV val detections, and repeats the key checks:
  * KF:      constant-velocity Kalman filter per track (position + velocity, the detector's velocity as a measurement),
             two-stage Hungarian association (detections with score >= S_HI first, then the rest), tracks kept alive on
             predictions for MAX_AGE frames, output = matched detections only (gaps left to the devkit).
  * KF_PRED: the same tracker, but alive unmatched tracks also output their KF-predicted box (score x PRED_DECAY), so
             the tracker fills its own gaps (SimpleTrack/ImmortalTracker-style output).
  * KF_RULE: KF + the hand-set fragment linker of section 12/17 (re-implemented here; checked to reproduce
             deca_gapfill_v1's VAL_HEUR tracks exactly from the released tracker).
Every arm is evaluated with the official devkit with prediction interpolation on (I1) and off (I0), all 7 classes,
and gets a paired scene bootstrap (10,000 resamples) via deca_gapfill_v2's exact per-scene AMOTA tables.
No parameter is tuned: all settings below were fixed before any evaluation; TRAIN32 AMOTA is reported as a sanity check.
Usage: run.py [--root PATH];  run.py eval ARM SPLIT INTERP;  run.py extract NAME RESULT_JSON INTERP."""
import os, sys
from pathlib import Path
def _root():
    """Work folder holding PCP-MV/ and the experiment folders. --root PATH or $TRACKING_ROOT; default: two levels up."""
    if '--root' in sys.argv:
        i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    r = Path(os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]).resolve()
    if not (r/'PCP-MV').is_dir(): sys.exit('pass --root PATH: the folder that contains PCP-MV/ (got %s)' % r)
    os.environ['TRACKING_ROOT'] = str(r); return r
def _out(name):
    p = _root()/name; p.mkdir(parents=True, exist_ok=True); return p
ROOT = _root(); OUT = _out('deca_second_tracker_v1')
import json, copy, subprocess, time
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'
DETS = ROOT/'PCP-MV/eval_results/results_nusc.json'
V1, V2 = ROOT/'deca_gapfill_v1', ROOT/'deca_gapfill_v2'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
GATE = {'car': 4, 'truck': 4, 'bus': 5.5, 'trailer': 3, 'pedestrian': 1, 'motorcycle': 13, 'bicycle': 3}  # released tracker's
S_HI, MAX_AGE, PRED_DECAY = 0.3, 6, 0.5
P0, QD, RD = np.diag([0.5, 0.5, 1., 1.]), np.array([0.05, 0.05, 0.5, 0.5]), np.diag([0.1, 0.1, 0.5, 0.5])
B, BOOT_SEED = 10000, 20261213

# ------------------------------------------------------------------ devkit evaluation and per-scene extraction (as v1/v2)
_v1 = (V1/'run.py').read_text(); _v2 = (V2/'run.py').read_text()
exec(_v1[_v1.index('def evaluate(arm, split, interp):'):_v1.index("if len(sys.argv) == 5 and sys.argv[1] == 'eval':")])
exec(_v2[_v2.index('def extract(name, path, interp):'):_v2.index("if len(sys.argv) == 5 and sys.argv[1] == 'extract':")])
if len(sys.argv) == 5 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()
if len(sys.argv) == 5 and sys.argv[1] == 'extract':
    extract(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()

# ------------------------------------------------------------------ the Kalman tracker
def score_filter(rows):            # the released driver's input filter
    return [r for r in rows if (r['detection_name'] == 'pedestrian' and r['detection_score'] > 0.1) or
            (r['detection_name'] != 'pedestrian' and r['detection_score'] > 0.025)]
class KFTracker:
    def __init__(self, emit_pred):
        self.emit_pred = emit_pred; self.tracks = []; self.next_id = 0
    def step(self, dets, dt):
        out = []
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        for t in self.tracks:                                   # predict
            t['x'] = F @ t['x']; t['P'] = F @ t['P'] @ F.T + np.diag(QD*max(dt, 1e-3))
        for c in CLASSES:
            D = [d for d in dets if d['detection_name'] == c]
            T = [t for t in self.tracks if t['cls'] == c]
            matched_t, matched_d = set(), set()
            for stage in (0, 1):                                 # two-stage association
                di = [i for i, d in enumerate(D) if i not in matched_d and ((d['detection_score'] >= S_HI) == (stage == 0))]
                ti = [j for j in range(len(T)) if j not in matched_t]
                if not di or not ti: continue
                pd = np.array([D[i]['translation'][:2] for i in di]); pt = np.array([T[j]['x'][:2] for j in ti])
                C = np.linalg.norm(pd[:, None] - pt[None], axis=2); C[C > GATE[c]] = 1e6
                for a, b in zip(*linear_sum_assignment(C)):
                    if C[a, b] < 1e6: matched_d.add(di[a]); matched_t.add(ti[b]); self._update(T[ti[b]], D[di[a]])
            for j, t in enumerate(T):
                if j in matched_t: t['age'] = 0; out.append(self._emit(t, t['det']['detection_score']))
                else:
                    t['age'] += 1
                    if self.emit_pred and t['age'] <= MAX_AGE: out.append(self._emit(t, t['last_score']*PRED_DECAY))
            for i, d in enumerate(D):                            # births from every unmatched filtered detection
                if i in matched_d: continue
                t = dict(cls=c, id=self.next_id, x=np.array(d['translation'][:2] + d['velocity'][:2], float), P=P0.copy(),
                         det=d, last_score=d['detection_score'], age=0)
                self.next_id += 1; self.tracks.append(t); out.append(self._emit(t, d['detection_score']))
        self.tracks = [t for t in self.tracks if t['age'] <= MAX_AGE]
        return out
    def _update(self, t, d):
        z = np.array(d['translation'][:2] + d['velocity'][:2], float)
        S = t['P'] + RD; K = t['P'] @ np.linalg.inv(S); t['x'] = t['x'] + K @ (z - t['x']); t['P'] = (np.eye(4) - K) @ t['P']
        t['det'] = d; t['last_score'] = d['detection_score']
    def _emit(self, t, score):
        d = t['det']; pos = [float(t['x'][0]), float(t['x'][1]), d['translation'][2]] if t['age'] else d['translation']
        return dict(translation=pos, size=d['size'], rotation=d['rotation'], velocity=[float(t['x'][2]), float(t['x'][3])],
                    tracking_id=str(t['id']), tracking_name=t['cls'], tracking_score=float(score))
def run_tracker(frames, dets_of, emit_pred):
    """frames: list of (token, scene index, first?, time s). Returns devkit results dict."""
    res, tr, last = {}, None, None
    for tok, si, first, ts in frames:
        if first: tr = KFTracker(emit_pred); last = ts
        dt = ts - last; last = ts
        res[tok] = [dict(sample_token=tok, **o) for o in tr.step(score_filter(copy.deepcopy(dets_of(tok))), dt)]
    return res

# ------------------------------------------------------------------ the hand-set fragment linker (section 12/17 rule)
def rule_link(results, frames):
    info = {t: (s, f, ts) for t, s, f, ts in frames}
    tracks = defaultdict(list)
    for t, rows in results.items():
        s, f, ts = info[t]
        for i, r in enumerate(rows): tracks[s, r['tracking_name'], r['tracking_id']].append((f, ts, t, i))
    for v in tracks.values(): v.sort()
    by = defaultdict(list)
    for k in tracks: by[k[0], k[1]].append(k)
    succ = {}
    for (s, c), ks in by.items():
        cand = []
        for kx in ks:
            ox = tracks[kx][-1]; rx = results[ox[2]][ox[3]]; px, vx = np.array(rx['translation'][:2]), np.array(rx['velocity'][:2])
            for ky in ks:
                oy = tracks[ky][0]; g = oy[0] - ox[0] - 1
                if ky == kx or g < 0 or g > 6: continue
                ry = results[oy[2]][oy[3]]; py, vy = np.array(ry['translation'][:2]), np.array(ry['velocity'][:2])
                d = float(np.linalg.norm(py - (px + 0.5*(vx + vy)*(oy[1] - ox[1])))); dn = d/np.sqrt(1 + g)
                if dn <= 1.0: cand.append((kx, ky, -np.log(1 - min(dn, 1.)/2)))
        if not cand: continue
        ends = sorted({a for a, _, _ in cand}); starts = sorted({b for _, b, _ in cand})
        ie, is_ = {k: i for i, k in enumerate(ends)}, {k: i for i, k in enumerate(starts)}
        C = np.full((len(ends), len(starts)), 1e6)
        for a, b, w in cand: C[ie[a], is_[b]] = w
        for a, b in zip(*linear_sum_assignment(C)):
            if C[a, b] < 1e6: succ[ends[a]] = starts[b]
    label = {k: '%s:%s' % (k[1], k[2]) for k in tracks}; has_pred = set(succ.values()); joins = 0
    for k in tracks:
        if k in has_pred: continue
        cur = k
        while cur in succ: cur = succ[cur]; label[cur] = label[k]; joins += 1
    out = {t: [dict(r) for r in rows] for t, rows in results.items()}
    for k, obs in tracks.items():
        for o in obs: out[o[2]][o[3]]['tracking_id'] = label[k]
    return out, joins

def write(arm, res, meta):
    (OUT/arm).mkdir(exist_ok=True); json.dump(dict(results=res, meta=meta), open(OUT/arm/'tracking_result.json', 'w'))
def metrics(d):
    s = json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']
    out = {c: dict(amota=s['amota'][c], ids=s['ids'][c], fp=s['fp'][c], fn=s['fn'][c]) for c in CLASSES}
    out['mean'] = dict(amota=float(np.mean([out[c]['amota'] for c in CLASSES]))); return out
def run_jobs(jobs, par):
    pending, live, bad = [j for j in jobs if not Path(j[3]).exists()], [], {}
    while pending or live:
        while pending and len(live) < par:
            n, argv, log, _ = pending.pop(0); Path(log).parent.mkdir(parents=True, exist_ok=True)
            live.append((n, subprocess.Popen(['nice', '-n', '19', sys.executable, __file__] + argv,
                                             stdout=open(log, 'w'), stderr=subprocess.STDOUT)))
        time.sleep(10)
        for n, p in list(live):
            if p.poll() is not None:
                live.remove((n, p)); print('JOB', n, 'exit', p.returncode, flush=True)
                if p.returncode: bad[n] = p.returncode
    assert not bad, 'jobs failed: %s' % bad

# ------------------------------------------------------------------ 1. linker re-implementation check (released tracker)
base_val = json.load(open(REL/'tracking_result.json')); META = base_val['meta']
val_frames, si = [], -1
for f in json.load(open(REL/'frames_meta.json'))['frames']:
    if f['first']: si += 1; fi = 0
    val_frames.append((f['token'], si, fi, f['timestamp'])); fi += 1
chk, _ = rule_link(base_val['results'], val_frames)
assert json.loads(json.dumps(chk)) == json.load(open(V1/'VAL_HEUR/tracking_result.json'))['results'], 'rule linker != v1 VAL_HEUR'
del chk, base_val
print('RULE LINKER reproduces deca_gapfill_v1 VAL_HEUR exactly', flush=True)

# ------------------------------------------------------------------ 2. tracks: TRAIN32 sanity, val arms
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
import trainio
train_scenes = trainio.load_inputs(ROOT)
json.dump([s['name'] for s in train_scenes], open(OUT/'train32_scenes.json', 'w'))
KEYS = ('sample_token', 'translation', 'size', 'rotation', 'velocity', 'detection_name', 'detection_score')
tr_frames, tr_dets = [], {}
for si_, s in enumerate(train_scenes):
    for fi_, f in enumerate(s['frames']):
        tr_frames.append((f['token'], si_, fi_ == 0, f['timestamp']*1e-6)); tr_dets[f['token']] = [{k: r[k] for k in KEYS} for r in f['rows']]
write('TRAIN_KF', run_tracker(tr_frames, tr_dets.get, False), META)
dets = json.load(open(DETS))['results']
vf = [(t, s, f == 0, ts) for t, s, f, ts in val_frames]
kf = run_tracker(vf, lambda t: dets[t], False); write('KF', kf, META)
write('KF_PRED', run_tracker(vf, lambda t: dets[t], True), META)
kr, nj = rule_link(kf, val_frames); write('KF_RULE', kr, META); del kr, dets
print('TRACKS written; KF boxes %d tracks %d; rule joins %d' % (sum(map(len, kf.values())),
      len({(r['tracking_name'], r['tracking_id']) for v in kf.values() for r in v}), nj), flush=True)
del kf

# ------------------------------------------------------------------ 3. official evaluations and per-scene tables
ARMS = ('KF', 'KF_PRED', 'KF_RULE')
BOOT = {'%s_I%d' % (a, i): (OUT/a/'tracking_result.json', i, OUT/a/('val_I%d' % i)) for a in ARMS for i in (1, 0)}
jobs = [('eval TRAIN_KF', ['eval', 'TRAIN_KF', 'train', '1'], OUT/'TRAIN_KF/train_I1/eval.log', OUT/'TRAIN_KF/train_I1/metrics_summary.json')]
jobs += [('eval %s I%d' % (a, i), ['eval', a, 'val', str(i)], OUT/a/('val_I%d' % i)/'eval.log', OUT/a/('val_I%d' % i)/'metrics_summary.json')
         for a in ARMS for i in (1, 0)]
jobs += [('extract ' + n, ['extract', n, str(p), str(i)], OUT/'boot'/n/'extract.log', OUT/'boot'/n/'per_scene.json')
         for n, (p, i, _) in BOOT.items()]
run_jobs(jobs, par=3)
M = {'TRAIN_KF': metrics(OUT/'TRAIN_KF/train_I1'), 'TRAIN_BASE': metrics(V1/'TRAIN_BASE/train_I1')}
for a in ('TRAIN_BASE', 'TRAIN_KF'):
    print('TRAIN %-10s mean %.2f  ' % (a, 100*M[a]['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*M[a][c]['amota']) for c in CLASSES), flush=True)
V = {'BASE_I1': metrics(REL), 'BASE_I0': metrics(V1/'VAL_BASE/val_I0'), 'RULE_I1': metrics(V1/'VAL_HEUR/val_I1')}
for n, (_, _, d) in BOOT.items(): V[n] = metrics(d)
for n, r in V.items():
    print('VAL %-12s mean %.2f  ' % (n, 100*r['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*r[c]['amota']) for c in CLASSES), flush=True)

# ------------------------------------------------------------------ 4. paired scene bootstrap (v2's exact, vectorised AMOTA)
BOOT.update({'BASE_I1': (None, 1, REL), 'BASE_I0': (None, 0, V1/'VAL_BASE/val_I0'), 'RULE_I1': (None, 1, V1/'VAL_HEUR/val_I1')})
SRC = {'BASE_I1': V2/'boot/BASE_I1', 'BASE_I0': V2/'boot/BASE_I0', 'RULE_I1': V2/'boot/HEUR_I1'}
L = 40; REC = np.linspace(0.1, 1, L).round(12)
TB = {}
for a in BOOT:
    sc = json.load(open((SRC.get(a) or OUT/'boot'/a)/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in BOOT for c in CLASSES])); K = len(scenes)
exec(_v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')])
PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}
for a, (_, _, d) in BOOT.items():
    off = json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']['amota']
    dm = max(abs(off[c] - amota_vec(PP[a, c], np.ones(K))[0]) for c in CLASSES)
    print('VALIDATE %-12s max |official - recomputed| %.2e' % (a, dm), flush=True); assert dm < 2e-3
rng = np.random.default_rng(BOOT_SEED)
draws = {a: np.zeros((B, len(CLASSES))) for a in BOOT}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in BOOT:
        for k, c in enumerate(CLASSES): draws[a][b, k] = amota_vec(PP[a, c], w)[0]
point = {a: np.array([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in BOOT}
COMP = [('KF_I1', 'BASE_I1'), ('KF_I1', 'KF_I0'), ('BASE_I1', 'BASE_I0'), ('KF_RULE_I1', 'KF_I1'), ('KF_RULE_I0', 'KF_I0'),
        ('KF_PRED_I1', 'KF_I1'), ('KF_PRED_I1', 'KF_PRED_I0'), ('KF_RULE_I1', 'KF_PRED_I1'), ('RULE_I1', 'BASE_I1')]
boot = {}
for a, b0 in COMP:
    key = '%s - %s' % (a, b0); r = {}
    for k, c in enumerate(CLASSES + ['mean']):
        if c == 'mean': d = 100*(draws[a].mean(1) - draws[b0].mean(1)); pt = 100*(point[a].mean() - point[b0].mean())
        else: d = 100*(draws[a][:, k] - draws[b0][:, k]); pt = 100*(point[a][k] - point[b0][k])
        r[c] = dict(delta=float(pt), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le_0=float(np.mean(d <= 0)))
    boot[key] = r; m = r['mean']
    print('BOOT %-26s mean %+.2f [%+.2f, %+.2f] p(<=0) %.4f | ' % (key, m['delta'], *m['ci95'], m['p_le_0']) +
          ' '.join('%s %+.2f' % (c[:4], r[c]['delta']) for c in CLASSES), flush=True)
json.dump(dict(settings=dict(S_HI=S_HI, MAX_AGE=MAX_AGE, PRED_DECAY=PRED_DECAY, gates=GATE, P0=P0.diagonal().tolist(),
                             Q=QD.tolist(), R=RD.diagonal().tolist()), rule_joins_kf=nj, train=M, val=V,
               point={a: dict(zip(CLASSES, map(float, v)), mean=float(v.mean())) for a, v in point.items()},
               bootstrap=boot, B=B, seed=BOOT_SEED, scenes=K), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
