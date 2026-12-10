"""Paired scene bootstrap on DEV49: max_age 5 (and 4, 6) vs B1R.
Resamples the 49 scenes with replacement (same resample for both arms), re-pools AssA-C/IDF1-C/switches with
the pinned scorer's combine functions, and reports 95% percentile CIs and the share of resamples with no gain."""
import copy, json, sys, time, types
import numpy as np
from pathlib import Path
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
ROOT = _root()
OUT = _out('deca_b1r_max_age5_dev49_bootstrap_v1')
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
import rivals, development as dev
B = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
SEED = 20261204
ARMS = {'B1R':3, 'AGE4':4, 'AGE5':5, 'AGE6':6}
base = rivals.load_tracker(ROOT)

def roll(scene, age):
    tr = base(hungarian=True, max_age=age); tr.reset()
    ids, prev = {}, None
    for f in scene['frames']:
        dt = 0. if prev is None else (f['timestamp']-prev)/1e6
        prev = f['timestamp']; tr.rival_packet = []
        out = tr.step_centertrack(copy.deepcopy(f['rows']), dt)
        ids[f['token']] = {r['det_uid']:str(r['tracking_id']) for r in out
                           if r['active'] and r['detection_name']=='pedestrian'}
    return ids

ev = ROOT/dev.EVAL
pins = json.loads(dev.checked(ev/'pre_label_lock.json', dev.LOCK))['code_sha256']
H = {n: dev.module(n, ev/'implementation_sources'/(n+'.py'), pins[n+'.py'])
     for n in ('inputs','te_provider','scoring','trackmetrics','truth')}
report = dev.module('dev_native_report', ROOT/dev.PILOT/'implementation_sources/report.py', dev.SCORER)
bundle = H['inputs'].bind(ROOT)
f0 = bundle['predictions']['F0']
archived = json.loads((ROOT/dev.NATIVE/'B1R.json').read_bytes())
entries = json.loads(dev.checked(ROOT/'deca_development_gpu_cache_0000_0048_v1/frame_source_index.json', dev.INDEX))['frames']
index = {f['sample_token']:f for f in entries}
native = {'F0':f0}; native.update({a:{} for a in ARMS})
for spec in bundle['scenes']:
    scene = dev.make_scene(spec, index, f0)
    for a,age in ARMS.items():
        native[a].update(dev.predictions(scene, spec, roll(scene, age), a, f0))
    dev.check_partition(spec, native['B1R'], archived)
gt = H['truth'].load(ROOT, bundle)

# Per-scene scoring, mirroring report.evaluate (same filter, matcher, HOTA/identity objects).
arms = ['F0'] + list(ARMS)
pred = {}
for a in arms[1:]:
    filt, _ = H['scoring'].eligible_predictions(dict(scenes=bundle['scenes'], predictions={'F0':native['F0'],'AQ_Q':native[a]}))
    pred['F0'], pred[a] = filt['F0'], filt['AQ_Q']
RADII = report.RADII
match = {r:types.FunctionType(H['scoring'].match_xy.__code__, dict(H['scoring'].match_xy.__globals__, RADIUS_M=float(r))) for r in RADII}
tm = H['trackmetrics']
hota, ident2 = tm.metric_objects()
hota.array_labels = np.asarray([1-r/4 for r in RADII]) - tm.TOL_M/4
identity = {2:ident2, 1:type(ident2)({'THRESHOLD':0.75-tm.TOL_M/4,'PRINT_CONFIG':False})}
names, groups, track, switches = [], [], {}, {}
pairs = report.pairs(arms)
for spec, truth in zip(bundle['scenes'], gt['scenes']):
    s = spec['scene_token']; names.append(s); groups.append(' / '.join(spec['coarse_recording_key']))
    toks = [f['sample_token'] for f in spec['frames']]
    for a in ('B1R','AGE4','AGE5','AGE6'):
        seq = tm.sequence(truth, {t:pred[a][t] for t in toks})
        track[s,a] = (hota.eval_sequence(seq), {r:identity[r].eval_sequence(seq) for r in RADII})
    for r in RADII:
        _, table, _ = report.fixed_scene(spec, truth, pred, arms, match[r], H['scoring'], None)
        for a in ('AGE4','AGE5','AGE6'):
            c = table[('all', report.contrast('B1R', a))]
            switches[s,r,a] = (c['baseline_switch_corrected']+c['switched_both'], c['new_switch_introduced']+c['switched_both'])

def pooled(keys):
    """keys: list of scene tokens (with repeats). Returns {(r,arm): (AssA, IDF1)} and switch sums."""
    out = {}
    uniq = {('%d|%s' % (i,s)):s for i,s in enumerate(keys)}
    for a in ('B1R','AGE4','AGE5','AGE6'):
        h = hota.combine_sequences({k:track[s,a][0] for k,s in uniq.items()})
        for i,r in enumerate(RADII):
            idf = identity[r].combine_sequences({k:track[s,a][1][r] for k,s in uniq.items()})
            out[r,a] = (float(h['AssA'][i]), float(idf['IDF1']))
    sw = {(r,a):tuple(sum(switches[s,r,a][j] for s in keys) for j in (0,1)) for r in RADII for a in ('AGE4','AGE5','AGE6')}
    return out, sw

full, fsw = pooled(names)
prev = json.load(open(ROOT/'deca_b1r_max_age5_dev49_v1/results.json'))['summary']
for r in RADII:
    for a in ARMS:
        m = prev[str(r)]['metrics'][a]
        assert abs(full[r,a][0]-m['AssA_C'])<1e-12 and abs(full[r,a][1]-m['IDF1_C'])<1e-12, ('pooled mismatch', r, a)
    assert fsw[r,'AGE5'][0] == {2:886,1:801}[r]
print('Per-scene scoring reproduces the pooled DEV49 result exactly', flush=True)

def deltas(m, sw):
    d = {}
    for r in RADII:
        for a in ('AGE4','AGE5','AGE6'):
            d['%dm %s dAssA_pp' % (r,a)] = 100*(m[r,a][0]-m[r,'B1R'][0])
            d['%dm %s dIDF1_pp' % (r,a)] = 100*(m[r,a][1]-m[r,'B1R'][1])
            d['%dm %s switches_prevented' % (r,a)] = sw[r,a][0]-sw[r,a][1]
    return d

point = deltas(full, fsw)
rng = np.random.default_rng(SEED)
n = len(names); draws = {k:[] for k in point}; t0 = time.time()
for b in range(B):
    keys = [names[i] for i in rng.integers(0, n, n)]
    for k,v in deltas(*pooled(keys)).items():
        draws[k].append(v)
    if b == 49: print('timing: %.1fs per 50 resamples' % (time.time()-t0), flush=True)
res = {}
print('\nPAIRED SCENE BOOTSTRAP | %d resamples of %d scenes | seed %d' % (B, n, SEED))
print('%-30s %9s %20s %12s' % ('quantity (variant - B1R)', 'point', '95% CI', 'P(<=0)'))
for k,v in point.items():
    x = np.asarray(draws[k]); lo, hi = np.percentile(x, [2.5, 97.5]); p = float(np.mean(x <= 0))
    res[k] = dict(point=v, ci95=[float(lo), float(hi)], share_resamples_le_0=p)
    print('%-30s %9.3f %9.3f to %7.3f %12.4f' % (k, v, lo, hi, p))

# Scene-level view: how many scenes improve / worsen for AGE5 at 2 m.
per = []
for s,g in zip(names, groups):
    m, sw = pooled([s])
    per.append(dict(scene=s, group=g, dAssA_pp=100*(m[2,'AGE5'][0]-m[2,'B1R'][0]),
                    dIDF1_pp=100*(m[2,'AGE5'][1]-m[2,'B1R'][1]), prevented=sw[2,'AGE5'][0]-sw[2,'AGE5'][1]))
cnt = lambda key: (sum(p[key]>1e-12 for p in per), sum(abs(p[key])<=1e-12 for p in per), sum(p[key]<-1e-12 for p in per))
print('\nAGE5 vs B1R at 2 m, scenes better / same / worse | AssA-C %s | IDF1-C %s | switches %s'
      % (cnt('dAssA_pp'), cnt('dIDF1_pp'), cnt('prevented')))
json.dump(dict(B=B, seed=SEED, scenes=n, bootstrap=res, per_scene_2m_AGE5=per), open(OUT/'results.json','w'), indent=1)
