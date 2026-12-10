"""Cost of B1R's empty-frame wipe and max_age=3 expiry on TRAIN32 pedestrian identity."""
import copy, json, sys
from collections import Counter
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
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
import rivals, trainio, metrics

base = rivals.load_tracker(ROOT)
NAMES = ['bicycle','bus','car','motorcycle','pedestrian','trailer','truck']

class NoWipe(base):
    def step_centertrack(self, results, time_lag):
        if not any(d['detection_name'] in NAMES for d in results):
            kept = []
            for t in self.tracks:
                if t['age'] < self.max_age:
                    t['age'] += 1; t['active'] = 0
                    if 'tracking' in t: t['ct'] = t['ct'] - t['tracking']
                    kept.append(t)
            self.tracks = kept
            return kept
        return super().step_centertrack(results, time_lag)

ARMS = {'B1R':(base,3), 'NOWIPE':(NoWipe,3)}
for k in (4,5,6,8,10,20):
    ARMS['AGE%d'%k] = (base,k)
    ARMS['NOWIPE_AGE%d'%k] = (NoWipe,k)

def roll(scene, cls, age, diag):
    tr = cls(hungarian=True, max_age=age); tr.reset()
    ids, prev = {}, None
    for f in scene['frames']:
        dt = 0. if prev is None else (f['timestamp']-prev)/1e6
        prev = f['timestamp']
        n_tracked = sum(r['detection_name'] in NAMES for r in f['rows'])
        live_ped = sum(t['detection_name']=='pedestrian' for t in tr.tracks)
        if n_tracked == 0:
            diag['empty_frames'] += 1
            diag['ped_tracks_alive_at_empty_frame'] += live_ped
        tr.rival_packet = []
        out = tr.step_centertrack(copy.deepcopy(f['rows']), dt)
        ids[f['token']] = {r['det_uid']:str(r['tracking_id']) for r in out
                           if r['active'] and r['detection_name']=='pedestrian'}
    return ids

scenes = trainio.load_inputs(ROOT)
owners = trainio.load_owners(ROOT, scenes)
preds, diags = {}, {}
for arm,(cls,age) in ARMS.items():
    preds[arm], diags[arm] = {}, Counter()
    for s in scenes:
        preds[arm].update(roll(s, cls, age, diags[arm]))
    print('rolled', arm, dict(diags[arm]), flush=True)

metrics.ARMS = tuple(ARMS)
metrics.COMPARISONS = tuple(('B1R',a) for a in ARMS if a!='B1R')
metrics.validate(scenes, preds, owners)
out = {'diagnostics':{a:dict(d) for a,d in diags.items()}, 'radii':{}}
for key,rad in (('owners','2m'),('owners_1m','1m')):
    ev = metrics.events_at(scenes, preds, owners, key)
    res = metrics.scope(ev.values(), scenes)
    out['radii'][rad] = res
    print(rad, 'continuations', res['counts']['continuations'])
    for a in ARMS:
        c = res['contrasts'].get(a+'_vs_B1R', {})
        print('  %-14s switches %4d | corrected %3s introduced %3s net %3s' % (a, res['counts']['switches'][a],
              c.get('corrected','-'), c.get('introduced','-'), c.get('net','-')))
    print('  by group:', {g:{a:v['counts']['switches'][a] for a in ('B1R','NOWIPE','AGE10','NOWIPE_AGE10')} for g,v in res['groups'].items()})
assert out['radii']['2m']['counts']['switches']['B1R']==558 and out['radii']['1m']['counts']['switches']['B1R']==513, 'baseline not reproduced'
print('BASELINE REPRODUCED 558 / 513')
json.dump(out, open(_out('deca_b1r_wipe_expiry_v1')/'results.json','w'), indent=1, sort_keys=True)

# Stratify by the original census category (2 m), to see which B1R switches each variant fixes or adds.
cen = json.load(open(ROOT/'deca_train32_b1r_switch_census_s4ginnlq/continuation_events.json'))
cat = {e['uid']:e['category'] for e in cen}
ev = metrics.events_at(scenes, preds, owners, 'owners')
strata = {}
for uid,e in ev.items():
    s = strata.setdefault(cat[uid], {a:Counter() for a in ('AGE5','AGE10','AGE20')})
    for a in s:
        b, c = e['switched']['B1R'], e['switched'][a]
        s[a]['n'] += 1; s[a]['b1r_sw'] += b; s[a]['corrected'] += b and not c; s[a]['introduced'] += c and not b
print('STRATA 2m (census category: arm n/B1R switches/corrected/introduced)')
for k,v in sorted(strata.items()):
    print('  %-26s' % k, ' | '.join('%s %d/%d/%d/%d' % (a,c['n'],c['b1r_sw'],c['corrected'],c['introduced']) for a,c in v.items()))
out['strata_2m'] = {k:{a:dict(c) for a,c in v.items()} for k,v in strata.items()}
json.dump(out, open(_out('deca_b1r_wipe_expiry_v1')/'results.json','w'), indent=1, sort_keys=True)
