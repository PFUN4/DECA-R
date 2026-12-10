from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
import types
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
out = _out('deca_b1r_track_confirmation_IHsZ4HbV')
src = root / 'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'
panel_src = root / 'deca_train_panel11_b1r_rival_audit_plcaava6/implementation_sources'

def load(folder, name, digest):
    path = folder / (name + '.py')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Archived source changed: ' + str(path))
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod

def save(name, value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    (out / name).write_bytes(raw)
    return sha256(raw).hexdigest()

def confirm_pairs(tr, rows, raw_cost, matches):
    allowed = np.asarray(raw_cost) < 1.e16
    native = [(int(i), int(j)) for i, j in matches]
    valid = {(i, j) for i, j in native if allowed[i, j]}
    occupied = {j for i, j in valid}
    proposals = {}

    for i, j in valid:
        selected = tr.tracks[j]
        if rows[i]['detection_name'] != 'pedestrian' or selected['detection_name'] != 'pedestrian':
            continue
        ident = str(selected['tracking_id'])
        history = tr.observations.get(ident, ())
        if (tr.hits[ident] != 1 or len(history) != 1
                or history[-1][0] != tr.prev_timestamp_us):
            continue
        alternatives = []
        for k in np.flatnonzero(allowed[i]):
            if k == j or tr.tracks[k]['detection_name'] != 'pedestrian':
                continue
            other = tr.observations.get(str(tr.tracks[k]['tracking_id']), ())
            # The archived replay clears observation history after any missed frame.
            if len(other) == 2 and other[-1][0] == tr.prev_timestamp_us:
                alternatives.append(int(k))
        if len(alternatives) == 1 and alternatives[0] not in occupied:
            proposals[i] = alternatives[0]

    demand = Counter(proposals.values())
    edits = {i: j for i, j in proposals.items() if demand[j] == 1}
    if not edits:
        return matches

    # A newly used column may have had a provisional, out-of-gate assignment.
    # Return that provisional row to the native unmatched-detection logic.
    destinations = set(edits.values())
    revised = [(i, edits.get(i, j)) for i, j in native if j not in destinations]
    if (len({i for i, j in revised}) != len(revised)
            or len({j for i, j in revised}) != len(revised)
            or {i for i, j in revised if allowed[i, j]} != {i for i, j in valid}):
        raise ValueError('One-to-one assignment or feasible detection population changed')
    tr.stats['overrides'] += len(edits)
    return np.asarray(revised, dtype=np.int64).reshape(-1, 2)

def challenge(base, motion):
    raw = (root / 'PCP-MV/tools/nusc_tracking/pub_tracker.py').read_bytes()
    if sha256(raw).hexdigest() != motion.RELEASE_SHA:
        raise ValueError('Native tracker source changed')
    edited = motion.clone_step(raw, base)
    edited.step_centertrack.__globals__['_component_assignment'] = confirm_pairs

    class Confirmation(edited):
        def reset(self):
            super().reset()
            self.hits = Counter()

        def step_centertrack(self, rows, elapsed):
            output = super().step_centertrack(rows, elapsed)
            self.hits.update(str(r['tracking_id']) for r in output
                             if r['active'] and r['detection_name'] == 'pedestrian')
            return output

    return Confirmation

def new_cross_owner_pairs(scenes, pred, owners, key):
    """Count observation pairs that CONFIRM newly links across known people."""
    total = 0
    for scene in scenes:
        counts = [Counter() for _ in range(4)]
        for frame in scene['frames']:
            token = frame['token']
            for r in frame['rows']:
                if r['detection_name'] != 'pedestrian' or r['ego_range_m'] >= 40:
                    continue
                uid = r['det_uid']
                person = owners[token][key].get(uid)
                if person is None:
                    continue
                a, b = (pred[arm][token][uid] for arm in ('B1R', 'CONFIRM'))
                for counter, value in zip(counts, (b, (b, person), (b, a), (b, a, person))):
                    counter[value] += 1
        any_b, same_b, any_ba, same_ba = (
            sum(n * (n - 1) // 2 for n in counter.values()) for counter in counts)
        total += (any_b - same_b) - (any_ba - same_ba)
    return total

def evaluate(tag, scenes, owner_loader, expected):
    pred = {'B1R': {}, 'CONFIRM': {}}
    edits = {}
    for scene in scenes:
        for arm, tracker in [('B1R', base), ('CONFIRM', candidate)]:
            ids, stats = motion.roll(scene, tracker, 'B1R')
            pred[arm].update(ids)
            if arm == 'CONFIRM':
                edits[scene['name']] = stats.get('overrides', 0)
        print(tag, scene['name'], '| overrides', edits[scene['name']], flush=True)

    pin = save(tag + '_predictions.json', pred)
    print(tag, 'PREDICTIONS FROZEN', pin, flush=True)
    owners = owner_loader(root, scenes)
    metrics.validate(scenes, pred, owners)
    passed, report = True, {}

    for radius, key in [('2m', 'owners'), ('1m', 'owners_1m')]:
        events = metrics.events_at(scenes, pred, owners, key)
        row = metrics.scope(events.values(), scenes)
        counts = row['counts']
        actual = (counts['continuations'], counts['switches']['B1R'])
        if radius in expected and actual != expected[radius]:
            raise ValueError('B1R reproduction failed at ' + radius + ': ' + str(actual))
        paired = row['contrasts']['CONFIRM_vs_B1R']
        cross = new_cross_owner_pairs(scenes, pred, owners, key)
        row['new_known_different_owner_pairs'] = cross
        report[radius] = row
        passed &= paired['corrected'] > 0 and paired['introduced'] == 0 and cross == 0
        print(tag, radius, counts, paired, '| new different-owner pairs', cross, flush=True)

    save(tag + '_results.json', dict(passed=passed, radii=report,
         overrides=edits, predictions_sha256=pin))
    print(tag, 'PASS' if passed else 'RETAIN B1R', flush=True)
    return passed

train = load(src, 'trainio', '933a192a0f8e59594ae95d5edb66c06e009f65d222f0ece1e688f56613ff47ad')
rivals = load(src, 'rivals', 'f6ea77c0fea97bae781637e6a69e085fb895c7c16cd92395a50253268d3659ad')
motion = load(src, 'motion', '6f3d5ad70cca94d17e9252e3349f69bff79365b7df8e6c3c6b32025fb59a81d5')
metrics = load(src, 'metrics', '8df109c39c956cad2be78787c9afa2d9dec0802fcd6e03d4f354eb1f3bb068c1')
metrics.ARMS = ('B1R', 'CONFIRM')
metrics.COMPARISONS = (metrics.ARMS,)
base = rivals.load_tracker(root)
candidate = challenge(base, motion)

# Three-frame control using the actual tracker before opening the scene caches.
frames = []
for n, positions in enumerate([[0.0], [0.04, 0.35], [0.33]]):
    token = 'fixture' + str(n)
    rows = [dict(det_uid=token+'-'+str(j), sample_token=token,
                 detection_name='pedestrian', translation=[x, 0., 0.],
                 velocity=[0., 0.], detection_score=.99, size=[.6, .6, 1.7],
                 rotation=[1., 0., 0., 0.]) for j, x in enumerate(positions)]
    frames.append(dict(token=token, timestamp=1000000+n*500000, rows=rows))
fixture = dict(frames=frames)
old, _ = motion.roll(fixture, base, 'B1R')
new, stats = motion.roll(fixture, candidate, 'B1R')
if not (old['fixture2']['fixture2-0'] == old['fixture1']['fixture1-1']
        and new['fixture2']['fixture2-0'] == new['fixture0']['fixture0-0']
        and stats.get('overrides') == 1):
    raise ValueError('Three-frame tracker control failed')
print('Actual tracker control PASS', flush=True)

if evaluate('TRAIN32', train.load_inputs(root), train.load_owners,
            {'2m': (5909, 558), '1m': (5874, 513)}):
    panel = load(panel_src, 'input', '935191429ce53c8555483755de3ec113cc29976dd428a595c19ee530a1c69241')
    features = load(panel_src, 'monday_features', '1dce94d1077642354fb3455dc71f11a8bec4ebf5934c834662a83501a6e626a0')
    labels = load(panel_src, 'labels11', '5ac58c8932b574f143d6f97795d6ff886604ebf8c3179284f341d09228c4b60c')
    scenes, _ = panel.load_public(root, train, features.scene_features)
    evaluate('PANEL11', scenes, labels.load_owners, {'2m': (3264, 421)})
print('COMPLETE', out)
