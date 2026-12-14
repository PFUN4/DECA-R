"""Does AMOTA reward withholding boxes, or only boxes scored like detections? (PCP-MV val, released detections)
Same Kalman tracker and settings as deca_second_tracker_v1 (KF, KF_PRED = own predicted boxes at 0.5 x last score, for
up to MAX_AGE frames including after the track's last detection). New arms vary only the emitted predictions:
  KF_P01      predictions at 0.01 x last score (SimpleTrack's nuScenes policy, Pang et al. Sec. 5.2), interior + terminal
  KF_P05_INT  predictions at 0.5 x, interior gaps only (frames before the track's next detection; terminal ones dropped)
  KF_P01_INT  predictions at 0.01 x, interior gaps only
Interior-only uses the track's future (offline); it separates the cost of terminal forecasts from in-gap boxes.
Evals at I1/I0, per-scene extracts, and the paired scene bootstrap of deca_second_tracker_v1 (same seed, B, scenes)."""
import sys, os, json, copy
from pathlib import Path
import numpy as np
ROOT = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; ST = ROOT/'deca_second_tracker_v1'
src = (ST/'run.py').read_text()
os.environ.setdefault('TRACKING_ROOT', str(ROOT))
pre = src[:src.index('# ------------------------------------------------------------------ 1. linker')]
pre = pre.replace("OUT = _out('deca_second_tracker_v1')", "OUT = Path(%r)" % str(OUT))
exec(pre)                                   # imports, constants, evaluate/extract, KFTracker, run_tracker, write, metrics, run_jobs
ARMS = {'KF_P01': (0.01, False), 'KF_P05_INT': (0.5, True), 'KF_P01_INT': (0.01, True)}
if not all((OUT/a/'tracking_result.json').exists() for a in ARMS):
    _emit0 = KFTracker._emit
    def _emit_tag(self, t, score):
        o = _emit0(self, t, score); o['_pred'] = bool(t['age']); o['_age'] = t['age']; return o
    KFTracker._emit = _emit_tag
    REL = ROOT/'PCP-MV/tools/nusc_tracking/res'; META = json.load(open(REL/'tracking_result.json'))['meta']
    vf, si = [], -1
    for f in json.load(open(REL/'frames_meta.json'))['frames']:
        if f['first']: si += 1
        vf.append((f['token'], si, f['first'], f['timestamp']))
    dets = json.load(open(ROOT/'PCP-MV/eval_results/results_nusc.json'))['results']
    res = run_tracker(vf, lambda t: dets[t], True)            # predictions tagged; score = last * PRED_DECAY (0.5)
    order = {tok: i for i, (tok, *_ ) in enumerate(vf)}; scene = {tok: s for tok, s, *_ in vf}
    last_real = {}                                             # (class, id) -> index of the track's last real detection
    for tok, rows in res.items():
        for r in rows:
            if not r['_pred']: k = (scene[tok], r['tracking_name'], r['tracking_id']); last_real[k] = max(last_real.get(k, -1), order[tok])
    for arm, (decay, interior) in ARMS.items():
        out = {}
        for tok, rows in res.items():
            keep = []
            for r in rows:
                r2 = {k: v for k, v in r.items() if not k.startswith('_')}
                if r['_pred']:
                    if interior and order[tok] > last_real[(scene[tok], r['tracking_name'], r['tracking_id'])]: continue
                    r2['tracking_score'] = r['tracking_score'] / PRED_DECAY * decay
                keep.append(r2)
            out[tok] = keep
        write(arm, out, META)
        print('TRACKS %s boxes %d' % (arm, sum(map(len, out.values()))), flush=True)
    chk = {tok: [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows] for tok, rows in res.items()}
    ref = json.load(open(ST/'KF_PRED/tracking_result.json'))['results']
    assert json.loads(json.dumps(chk)) == ref, 'untagged run != deca_second_tracker_v1 KF_PRED'
    print('CHECK: regenerated 0.5x run equals deca_second_tracker_v1 KF_PRED exactly', flush=True)
    del res, chk, ref, dets
BOOT = {'%s_I%d' % (a, i): (OUT/a/'tracking_result.json', i, OUT/a/('val_I%d' % i)) for a in ARMS for i in (1, 0)}
jobs = [('eval %s I%d' % (a, i), ['eval', a, 'val', str(i)], OUT/a/('val_I%d' % i)/'eval.log', OUT/a/('val_I%d' % i)/'metrics_summary.json')
        for a in ARMS for i in (1, 0)]
jobs += [('extract ' + n, ['extract', n, str(p), str(i)], OUT/'boot'/n/'extract.log', OUT/'boot'/n/'per_scene.json')
         for n, (p, i, _) in BOOT.items()]
run_jobs(jobs, par=int(os.environ.get('PAR', 2)))
for a in ('KF', 'KF_PRED'):
    for i in (1, 0): BOOT['%s_I%d' % (a, i)] = (None, i, ST/a/('val_I%d' % i))
V = {n: metrics(d) for n, (_, _, d) in BOOT.items()}
for n, r in sorted(V.items()):
    print('VAL %-14s mean %.2f  ' % (n, 100*r['mean']['amota']) + ' '.join('%s %.2f' % (c[:4], 100*r[c]['amota']) for c in CLASSES), flush=True)
_v2 = (ROOT/'deca_gapfill_v2/run.py').read_text()
L = 40; REC = np.linspace(0.1, 1, L).round(12); TB = {}
for a in BOOT:
    d = (OUT if a.rsplit('_I', 1)[0] in ARMS else ST)/'boot'/a
    sc = json.load(open(d/'per_scene.json')); TB[a] = {c: {s['token']: s for s in sc[c]} for c in CLASSES}
scenes = sorted(set.intersection(*[set(TB[a][c]) for a in BOOT for c in CLASSES])); K = len(scenes)
exec(_v2[_v2.index('def prep(a, c):'):_v2.index('PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}')])
PP = {(a, c): prep(a, c) for a in BOOT for c in CLASSES}
for a, (_, _, d) in BOOT.items():
    off = json.load(open(Path(d)/'metrics_summary.json'))['label_metrics']['amota']
    dm = max(abs(off[c] - amota_vec(PP[a, c], np.ones(K))[0]) for c in CLASSES); assert dm < 2e-3, (a, dm)
rng = np.random.default_rng(BOOT_SEED); draws = {a: np.zeros((B, len(CLASSES))) for a in BOOT}
for b in range(B):
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
    for a in BOOT:
        for k, c in enumerate(CLASSES): draws[a][b, k] = amota_vec(PP[a, c], w)[0]
point = {a: np.array([amota_vec(PP[a, c], np.ones(K))[0] for c in CLASSES]) for a in BOOT}
COMP = [(a + '_I1', 'KF_I1') for a in ARMS] + [(a + '_I1', 'KF_PRED_I1') for a in ARMS] + [(a + '_I1', a + '_I0') for a in ARMS]
boot = {}
for a, b0 in COMP:
    key = '%s - %s' % (a, b0); r = {}
    for k, c in enumerate(CLASSES + ['mean']):
        if c == 'mean': d = 100*(draws[a].mean(1) - draws[b0].mean(1)); pt = 100*(point[a].mean() - point[b0].mean())
        else: d = 100*(draws[a][:, k] - draws[b0][:, k]); pt = 100*(point[a][k] - point[b0][k])
        r[c] = dict(delta=float(pt), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le_0=float(np.mean(d <= 0)))
    boot[key] = r; m = r['mean']
    print('BOOT %-28s mean %+.2f [%+.2f, %+.2f] | ped %+.2f' % (key, m['delta'], *m['ci95'], r['pedestrian']['delta']), flush=True)
json.dump(dict(arms={a: dict(decay=d, interior_only=i) for a, (d, i) in ARMS.items()}, val=V,
               point={a: dict(zip(CLASSES, map(float, v)), mean=float(v.mean())) for a, v in point.items()},
               bootstrap=boot, B=B, seed=BOOT_SEED, scenes=K), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
