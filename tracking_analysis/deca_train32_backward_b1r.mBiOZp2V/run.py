from pathlib import Path
import hashlib, json, sys
import numpy as np

def reverse(scene):
    frames = scene['frames']
    end = frames[-1]['timestamp']
    reversed_frames = []
    for frame in reversed(frames):
        rows = [dict(d, velocity=[-float(v) for v in d['velocity']]) for d in frame['rows']]
        reversed_frames.append(dict(frame, timestamp=end-frame['timestamp'], rows=rows))
    return dict(scene, frames=reversed_frames)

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
root = _root()
out = _out('deca_train32_backward_b1r.mBiOZp2V')
prior = root/'deca_b1r_single_assignment_v1_9e4ca85bdc51'
pins = {'data.py':'154ef933a49c11f0ad67c9be29b80a3e7724ebd723ab0e1050babd22356fea8b',
        'outcomes.py':'96cf5ead64a1974af08642b9e5e944c5c69d0fa30094c3277dc89b891487fc63'}
stage = next((p for p in sorted(prior.glob('launch.*')) if all((p/n).is_file() and
             hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in pins.items())), None)
if stage is None:
    raise SystemExit('Missing verified data reader and scorer from the isolated-fork run.')
sys.path.insert(0, str(stage))
import data, outcomes

old = root/data.TRAIN_RUN
lock = json.loads(data.checked(old/'prediction_lock.json', data.TRAIN_LOCK))

def load(name):
    return data.module(old/'implementation_sources', name, lock['source_sha256'][name])

train = load('trainio')
rivals = load('rivals')
motion = load('motion')
tracker = rivals.load_tracker(root)
scenes, meta = data.train_geometry(root, train)
native = json.loads(data.checked(old/'B1R_ids.json', lock['prediction_sha256']['B1R']))

back = {}
for i, scene in enumerate(scenes, 1):
    forward, _ = motion.roll(scene, tracker, 'B1R')
    backward, _ = motion.roll(reverse(scene), tracker, 'B1R')
    assert forward == {f['token']:native[f['token']] for f in scene['frames']}
    assert set(forward)==set(backward) and not (back.keys() & backward.keys())
    assert all(forward[t].keys()==backward[t].keys() for t in forward)
    back.update(backward)
    print('TRACKED', i, '/', len(scenes), scene['name'], flush=True)

assert len(scenes)==32 and len(back)==len(native)==1272
p = out/'backward_ids.json'
p.write_text(json.dumps(back, sort_keys=True))
digest = hashlib.sha256(p.read_bytes()).hexdigest()
print('REVERSE PREDICTIONS FROZEN', digest, flush=True)

def evaluator(name):
    return data.module(root/data.SCORER, name, data.SCORER_PINS[name])

truth = evaluator('truth')
reader = truth.reader(root)
data.add_poses(root, scenes, meta, truth, reader)
specs = [dict(scene_name=s['name'], scene_token=s['scene_token'], ordinal=s['ordinal'],
              log_token=s['log_token'], coarse_recording_key=s['group'],
              frames=[dict(sample_token=f['token'], frame_index=f['frame_index'],
                           sample_timestamp_us=f['timestamp'], ego_translation=f['ego_translation'])
                      for f in s['frames']]) for s in scenes]
refs = truth._load(root, specs, truth.TABLES, reader, print)
truth.recheck(root, refs)
owners = train.load_owners(root, scenes)
evaluator('te_provider')
tm = evaluator('trackmetrics')
tm.controls()
outcomes.controls(tm)

gt = {s['scene_name']:s for s in refs['scenes']}
h, _ = tm.metric_objects()
h.array_labels = np.array([.5,.75])-tm.TOL_M/4
rows, assoc = {}, {}
for s in scenes:
    n = s['name']
    baseline, paired = outcomes.scene_evaluator(s, gt[n], owners, native, tm)
    rows[n] = {'forward':baseline, 'backward':paired(back)}
    for arm, ids in [('forward',native), ('backward',back)]:
        dets = {f['token']:[dict(tracking_id=ids[f['token']][d['det_uid']],translation=d['translation'])
                            for d in f['rows'] if d['detection_name']=='pedestrian' and d['ego_range_m']<40]
                for f in s['frames']}
        assoc[n,arm] = h.eval_sequence(tm.sequence(gt[n],dets))

groups = {'ALL':[s['name'] for s in scenes]}
for s in scenes:
    groups.setdefault(' / '.join(s['group']),[]).append(s['name'])

report = {}
for group, names in groups.items():
    by_radius = {'2m':{}, '1m':{}}
    for arm in ('forward','backward'):
        aa = h.combine_sequences({n:assoc[n,arm] for n in names})['AssA']
        for j,r in enumerate(by_radius):
            v = {k:sum(rows[n][arm][r][k] for n in names)
                 for k in ('IDS','corrected','introduced','IDTP','IDFP','IDFN')}
            v['AssA_C'] = float(aa[j])
            v['IDF1_C'] = 2*v['IDTP']/max(2,2*v['IDTP']+v['IDFP']+v['IDFN'])
            by_radius[r][arm] = v
    report[group] = by_radius

totals = report['ALL']
for r, expected in [('2m',(558,5776,76.8463)),('1m',(513,5707,77.1173))]:
    b = totals[r]['forward']
    assert (b['IDS'],b['IDTP'],round(100*b['AssA_C'],4)) == expected

passed = (all(z['backward']['IDS'] < z['forward']['IDS'] for z in totals.values()) and
          all(totals['2m']['backward'][k] >= totals['2m']['forward'][k] for k in ('AssA_C','IDTP')))

print('DIRECTION TEST | group / radius / arm / IDS / fixed / new / AssA-C% / IDF1-C%')
for g, table in report.items():
    for r, arms in table.items():
        for a,v in arms.items():
            print(g,r,a,v['IDS'],v['corrected'],v['introduced'],
                  '%.4f %.4f' % (100*v['AssA_C'],100*v['IDF1_C']))
decision = 'ADVANCE_TO_PANEL11' if passed else 'RETAIN_FORWARD_B1R'
(out/'results.json').write_text(json.dumps(dict(scores=report,decision=decision,
                              backward_ids_sha256=digest),sort_keys=True))
print('DECISION',decision)
print('COMPLETE',out/'results.json',flush=True)
