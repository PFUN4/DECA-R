"""DEV49 check of B1R with max_age=5 (selected on TRAIN32), with max_age 4 and 6 as context.
Pass rule fixed before scoring (same as the MOTION DEV pilot): vs B1R, fewer switches at 2 m and 1 m,
higher AssA-C at 2 m and 1 m, IDF1-C not lower at 2 m, fewer 2 m switches outside the dominant group."""
import copy, json, sys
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
OUT = _out('deca_b1r_max_age5_dev49_v1')
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
import rivals, development as dev

ARMS = {'B1R':3, 'AGE4':4, 'AGE5':5, 'AGE6':6}
base = rivals.load_tracker(ROOT)

def roll(scene, age):
    tr = base(hungarian=True, max_age=age); tr.reset()
    ids, prev = {}, None
    for f in scene['frames']:
        dt = 0. if prev is None else (f['timestamp']-prev)/1e6
        prev = f['timestamp']
        tr.rival_packet = []
        out = tr.step_centertrack(copy.deepcopy(f['rows']), dt)
        ids[f['token']] = {r['det_uid']:str(r['tracking_id']) for r in out
                           if r['active'] and r['detection_name']=='pedestrian'}
    return ids

ev = ROOT/dev.EVAL
pins = json.loads(dev.checked(ev/'pre_label_lock.json', dev.LOCK))['code_sha256']
helpers = {n: dev.module(n, ev/'implementation_sources'/(n+'.py'), pins[n+'.py'])
           for n in ('inputs','te_provider','scoring','trackmetrics','truth')}
report = dev.module('dev_native_report', ROOT/dev.PILOT/'implementation_sources/report.py', dev.SCORER)
bundle = helpers['inputs'].bind(ROOT)
f0 = bundle['predictions']['F0']
archived = json.loads((ROOT/dev.NATIVE/'B1R.json').read_bytes())
entries = json.loads(dev.checked(ROOT/'deca_development_gpu_cache_0000_0048_v1/frame_source_index.json', dev.INDEX))['frames']
index = {f['sample_token']:f for f in entries}
arms = {'F0':f0}; arms.update({a:{} for a in ARMS})
for spec in bundle['scenes']:
    scene = dev.make_scene(spec, index, f0)
    for a,age in ARMS.items():
        arms[a].update(dev.predictions(scene, spec, roll(scene, age), a, f0))
    dev.check_partition(spec, arms['B1R'], archived)
print('B1R reproduces archived DEV49 identity partition on all 49 scenes', flush=True)
gt = helpers['truth'].load(ROOT, bundle)
result = report.evaluate(bundle['scenes'], gt['scenes'], arms, helpers['scoring'], helpers['trackmetrics'],
                         saved=json.loads(dev.checked(ev/'results.json', dev.RESULT)))

summary = {}
for r in ('2','1'):
    row = result['pooled'][r]; c = dev.contrasts(row); m = row['metrics']
    n, assa, idf1, tp, cont = dev.FROZEN[r]
    assert c['AGE5_vs_B1R']['left_switches']==n and abs(m['B1R']['AssA_C']*100-assa)<=5.1e-5 \
        and abs(m['B1R']['IDF1_C']*100-idf1)<=5.1e-5, 'B1R DEV49 baseline not reproduced at %s m' % r
    summary[r] = dict(metrics=m, contrasts={a:c[a+'_vs_B1R'] for a in ARMS if a!='B1R'},
                      shared=row['shared_counts'])
    print('DEV49 %s m | B1R baseline reproduced (%d switches)' % (r, n))
    for a in ARMS:
        cc = c.get(a+'_vs_B1R')
        print('  %-5s AssA-C %.4f  IDF1-C %.4f  switches %4d  %s' % (a, 100*m[a]['AssA_C'], 100*m[a]['IDF1_C'],
              cc['right_switches'] if cc else n, '' if not cc else 'corrected %d introduced %d net %d' %
              (cc['corrected'], cc['introduced'], cc['net_prevented'])))
groups = []
for g in result['groups']:
    c = dev.contrasts(g['scores']['2'])
    groups.append(dict(group=g['group'], scenes=g['scenes'], AGE5=c['AGE5_vs_B1R'],
                       AssA_C={a:g['scores']['2']['metrics'][a]['AssA_C'] for a in ('B1R','AGE5')}))
    print('GROUP 2m', ' / '.join(g['group']), g['scenes'], 'scenes | AGE5 vs B1R', c['AGE5_vs_B1R'])
rest = dev.contrasts(result['without_dominant']['2'])['AGE5_vs_B1R']
print('2m WITHOUT', ' / '.join(result['excluded_group']), rest)
m = {r:summary[r]['metrics'] for r in summary}
checks = {
 'fewer_switches_2m_and_1m': all(summary[r]['contrasts']['AGE5']['net_prevented']>0 for r in summary),
 'higher_AssA_C_2m_and_1m': all(m[r]['AGE5']['AssA_C']>m[r]['B1R']['AssA_C'] for r in m),
 'IDF1_C_not_lower_2m': m['2']['AGE5']['IDF1_C']>=m['2']['B1R']['IDF1_C'],
 'fewer_switches_outside_dominant_2m': rest['net_prevented']>0}
decision = 'AGE5_PASSES_DEV49' if all(checks.values()) else 'RETAIN_B1R'
print('DECISION', decision, checks)
json.dump(dict(summary=summary, groups_2m=groups, without_dominant_2m=rest, checks=checks, decision=decision),
          open(OUT/'results.json','w'), indent=1, sort_keys=True)
