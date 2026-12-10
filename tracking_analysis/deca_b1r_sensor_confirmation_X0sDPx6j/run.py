import ast
import json
from collections import Counter
from hashlib import sha256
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
root = _root()
out = _out('deca_b1r_sensor_confirmation_X0sDPx6j')
old = root / 'deca_b1r_track_confirmation_IHsZ4HbV'

# Reuse the exact assignment rule and native tracker control from the completed run.
archive = old / 'run.py'
tree = ast.parse(archive.read_text())
cut, = [i for i, n in enumerate(tree.body) if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call) and isinstance(n.test.func, ast.Name)
        and n.test.func.id == 'evaluate']
tree.body = tree.body[:cut]
ref = {'__file__': str(out / 'run.py'), '__name__': 'age_reference'}
exec(compile(tree, str(archive), 'exec'), ref)
load, save = ref['load'], ref['save']
train, motion, metrics = (ref[n] for n in ('train', 'motion', 'metrics'))

def unit(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite sensor descriptor')
    norm = np.linalg.norm(x)
    return x / norm if norm else None

def encode(contexts):
    result = {}
    for ctx in contexts:
        rows, a = ctx['native_rows'], ctx['arrays']
        images, views = a['raw_rgb_roi'], a['rgb_view_valid']
        points, available = a['raw_lidar_roi'], a['availability']
        if (images.shape != (len(rows), 6, 256) or views.shape != (len(rows), 6)
                or points.shape != (len(rows), 256) or available.shape != (len(rows), 2)):
            raise ValueError('Unexpected sensor packet dimensions')
        for j, row in enumerate(rows):
            rgb = tuple(unit(v) if ok else None for v, ok in zip(images[j], views[j]))
            lidar = unit(points[j]) if available[j, 1] else None
            result[row['det_uid']] = (rgb, lidar)
    return result

def vote(current, incumbent, alternative):
    qr, ql = current
    ir, il = incumbent
    ar, al = alternative
    margins = [float(q @ a) - float(q @ i) for q, i, a in zip(qr, ir, ar)
               if all(v is not None for v in (q, i, a))]
    if not margins or any(v is None for v in (ql, il, al)):
        return 'missing'
    if sum(margins) > 0 and float(ql @ al) > float(ql @ il):
        return 'accept'
    return 'disagree_or_tie'

age_hook = ref['confirm_pairs']

def gated(tr, rows, cost, native):
    proposals = age_hook(tr, rows, cost, native)
    before = {int(i): int(j) for i, j in native}
    edits = {}
    for i, j in proposals:
        i, j = int(i), int(j)
        k = before[i]
        if j == k:
            continue
        decision = vote(features[rows[i]['det_uid']],
                        features[tr.tracks[k]['det_uid']],
                        features[tr.tracks[j]['det_uid']])
        tr.stats[decision] += 1
        if decision == 'accept':
            edits[i] = j
        else:
            tr.stats['overrides'] -= 1
    if not edits:
        return native
    used = set(edits.values())
    revised = [(i, edits.get(i, j)) for i, j in before.items() if j not in used]
    if len({j for i, j in revised}) != len(revised):
        raise ValueError('Duplicate track assignment')
    return np.asarray(revised, dtype=np.int64).reshape(-1, 2)

def evaluate(tag, scenes, descriptors, predictions, read_owners, expected):
    global features
    votes = Counter()
    predictions['DUAL'] = {}
    for scene in scenes:
        features = descriptors[scene['name']]
        uids = {r['det_uid'] for f in scene['frames'] for r in f['rows']
                if r['detection_name'] == 'pedestrian'}
        if set(features) != uids:
            raise ValueError('Sensor UID mismatch: ' + scene['name'])
        if tag == 'PANEL11':
            ids, _ = motion.roll(scene, ref['base'], 'B1R')
            predictions['B1R'].update(ids)
        ids, counts = motion.roll(scene, candidate, 'B1R')
        predictions['DUAL'].update(ids)
        votes.update(counts)
        print(tag, scene['name'], '| accepted', counts.get('accept', 0), flush=True)

    digest = save(tag + '_predictions.json', predictions)
    print(tag, 'FROZEN', digest, '| votes', dict(votes), flush=True)
    owners = read_owners(root, scenes)
    metrics.ARMS = tuple(['B1R'] + [a for a in predictions if a != 'B1R'])
    metrics.COMPARISONS = tuple(('B1R', a) for a in metrics.ARMS[1:])
    metrics.validate(scenes, predictions, owners)
    report, passed = {}, True
    for radius, key in [('2m', 'owners'), ('1m', 'owners_1m')]:
        events = metrics.events_at(scenes, predictions, owners, key)
        row = metrics.scope(events.values(), scenes)
        counts = row['counts']
        actual = (counts['continuations'], counts['switches']['B1R'])
        if radius in expected and actual != expected[radius]:
            raise ValueError('B1R reproduction failed: ' + str(actual))
        if 'CONFIRM' in predictions:
            previous = row['contrasts']['CONFIRM_vs_B1R']
            if (previous['corrected'], previous['introduced']) != (28, 38):
                raise ValueError('Previous age-only result differs')
        paired = row['contrasts']['DUAL_vs_B1R']
        cross = ref['new_cross_owner_pairs'](
            scenes, {'B1R': predictions['B1R'], 'CONFIRM': predictions['DUAL']}, owners, key)
        row['new_known_different_owner_pairs'] = cross
        report[radius] = row
        passed &= paired['corrected'] > 0 and paired['introduced'] == 0 and cross == 0
        print(tag, radius, counts, paired, '| new different-owner pairs', cross, flush=True)
    save(tag + '_results.json', dict(passed=passed, votes=dict(votes), radii=report,
                                     predictions_sha256=digest))
    print(tag, 'PASS' if passed else 'RETAIN B1R', flush=True)
    return passed

raw = (old / 'TRAIN32_predictions.json').read_bytes()
if sha256(raw).hexdigest() != '83f4d052ac2f687c16c92a734cfb1b6e14f6f0e2304e7def2bb907aa0b325533':
    raise ValueError('Frozen TRAIN32 predictions differ')
saved = json.loads(raw)
ref['confirm_pairs'] = gated
candidate = ref['challenge'](ref['base'], motion)

# Exercise a tied vote and a corroborated change on the actual tracker.
u, v = np.eye(2)
same, other = ((u,), u), ((v,), v)
features = {r['det_uid']: same for f in ref['fixture']['frames'] for r in f['rows']}
control, _ = motion.roll(ref['fixture'], candidate, 'B1R')
if control != ref['old']:
    raise ValueError('A tied vote changed the native assignment')
features['fixture1-1'] = other
control, stats = motion.roll(ref['fixture'], candidate, 'B1R')
if control != ref['new'] or stats.get('accept') != 1:
    raise ValueError('Sensor agreement failed the three-frame control')
print('Sensor controls PASS', flush=True)

fit = load(root / 'deca_primary_train_paired_f0_aqq_0032_pilot_v1/implementation_sources',
           'inputs', '0443354cae1d57cd925ada05e1156230cac46014110dc717555927a0506c7849')
ledger, blocks = fit.Ledger(), {}
for suffix, pin in fit.MANIFESTS.items():
    records = fit.observations(root, suffix, pin, ledger)[3]
    for record in records:
        blocks[record['scene_name']] = encode(record['contexts'])
    del records, record
    print('Bound RGB and LiDAR', suffix, flush=True)
ledger.closeout()

if evaluate('TRAIN32', train.load_inputs(root), blocks, saved, train.load_owners,
            {'2m': (5909, 558), '1m': (5874, 513)}):
    src = ref['panel_src']
    panel = load(src, 'input', '935191429ce53c8555483755de3ec113cc29976dd428a595c19ee530a1c69241')
    labels = load(src, 'labels11', '5ac58c8932b574f143d6f97795d6ff886604ebf8c3179284f341d09228c4b60c')
    scenes, blocks = panel.load_public(root, train, encode)
    evaluate('PANEL11', scenes, blocks, {'B1R': {}}, labels.load_owners, {'2m': (3264, 421)})
print('COMPLETE', out)
