"""Collect online two-pedestrian decisions from native B1R's own assignment matrix."""
import ast
import copy
import hashlib
import sys
import types
from pathlib import Path

import numpy as np


def require(value, message):
    if not value:
        raise ValueError('TRAIN B1R pairs: ' + message)


def _inspect(tracker, rows, matrix):
    """Keep a read-only copy of the cost and row/column provenance the solver sees."""
    require(not tracker.rival_packet, 'multiple solver calls in a step')
    cost = np.asarray(matrix)
    require(cost.shape == (len(rows), len(tracker.tracks)), 'unexpected solver shape')
    tracker.rival_packet.append((
        [(r['det_uid'], r['detection_name']) for r in rows],
        [(r['det_uid'], r['detection_name'], r['tracking_id'], bool(r['active']))
         for r in tracker.tracks], cost.copy()))
    return matrix


def load_tracker(root):
    directory = Path(root) / 'PCP-MV/tools/nusc_tracking'

    def checked(name, pin):
        b = (directory / name).read_bytes()
        require(hashlib.sha256(b).hexdigest() == pin, 'source SHA256 differs: ' + name)
        return b

    helper = checked('track_utils.py', 'cc0880c00085a30c710d933a4a2b09a0a274ec5622d3f5b31f1087d3d3078d56')
    native = checked('pub_tracker.py', '5e47c0185a1692bc3e34f49e9f3e5b9b3bb4b0a083a25dc88392667bcf81bc0b')
    module = types.ModuleType('track_utils')
    module.__file__ = str(directory / 'track_utils.py')
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    sys.modules['track_utils'] = module
    exec(compile(helper, module.__file__, 'exec'), module.__dict__)
    tree = ast.parse(native)
    step, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'step_centertrack']
    rejected = ast.parse('unmatched_dets.append(m[0])').body[0]
    places = [(n.body, i) for n in ast.walk(step) if isinstance(n, ast.If)
              for i, s in enumerate(n.body) if ast.dump(s) == ast.dump(rejected)]
    require(len(places) == 1, 'unexpected retention branch')
    body, i = places[0]
    body.insert(i + 1, ast.copy_location(ast.parse('unmatched_tracks.append(m[1])').body[0], body[i]))
    calls = [n for n in ast.walk(step) if isinstance(n, ast.Call) and
             (getattr(n.func, 'id', '') in ('linear_sum_assignment', 'linear_assignment') or
              getattr(n.func, 'attr', '') in ('linear_sum_assignment', 'linear_assignment'))]
    if len(calls) == 1 and len(calls[0].args) == 1:
        c = calls[0]
        # Observe the exact matrix passed to the solver and return it unchanged.
        wrapped = ast.Call(func=ast.Name('_inspect_rivals', ast.Load()),
                           args=[ast.Name('self', ast.Load()), ast.Name('results', ast.Load()), c.args[0]], keywords=[])
        c.args[0] = ast.copy_location(wrapped, c.args[0])
    else:
        # The release may name the solver through a helper. Capture the native
        # cost at its matched-index validation loop, before tracks are updated.
        loops = [(body, j) for n in ast.walk(step) for body in (getattr(n,'body',None),getattr(n,'orelse',None))
                 if isinstance(body,list) for j, stmt in enumerate(body) if isinstance(stmt,ast.For)
                 and isinstance(stmt.iter,ast.Name) and stmt.iter.id=='matched_indices'
                 and any(ast.dump(k)==ast.dump(rejected) for k in ast.walk(stmt))]
        require(len(loops)==1, 'unexpected Hungarian invocation and rejection loop')
        body, j = loops[0]
        watch = ast.parse('if len(results) and len(self.tracks):\n    _inspect_rivals(self, results, dist)').body[0]
        body.insert(j, ast.copy_location(watch, body[j]))
    namespace = {'__file__': str(directory / 'pub_tracker.py'), '__name__': 'b1r_rival_tracker',
                 '_inspect_rivals': _inspect}
    exec(compile(ast.fix_missing_locations(tree), namespace['__file__'], 'exec'), namespace)
    tracker_type = namespace['PubTracker']
    # Exercise the real verified code before opening any TRAIN files.
    def detection(token, person, x):
        return dict(det_uid=token+person, detection_name='pedestrian', translation=[x,0.,0.],
                    detection_score=0.99, velocity=[0.,0.], rotation=[1.,0.,0.,0.],
                    size=[0.6,0.6,1.7], sample_token=token)
    fixture = {'frames': [dict(token=t, timestamp=stamp, rows=[detection(t,'a',a), detection(t,'b',b)])
                          for t,stamp,a,b in [('t0',1000000,0.,0.7), ('t1',1500000,0.1,0.6)]]}
    ids = {}
    sample = list(replay(fixture, tracker_type, ids))
    require(len(sample)==1 and sample[0]['previous_uids']==['t0a','t0b'] and
            sample[0]['current_uids']==['t1a','t1b'] and set(ids)=={'t0','t1'} and
            np.allclose(sample[0]['costs_m'], [[0.1,0.6],[0.6,0.1]], atol=1e-6),
            'actual B1R scene start, association or cost-axis control')
    return tracker_type


def _pairs(packet, active_ids, previous_rows):
    """Isolated complete bipartite components using all live columns including inactive rivals."""
    rows, cols, costs = packet
    require(np.all(np.isfinite(costs)), 'non-finite solver costs')
    # The pinned native gate uses 1e18 for forbidden class/distance edges.
    graph = costs < 1e16
    for a in range(len(rows)):
        uid_a, cls_a = rows[a]
        if cls_a != 'pedestrian':
            continue
        js = np.flatnonzero(graph[a])
        if len(js) != 2:
            continue
        j, k = js
        left = np.flatnonzero(graph[:, j])
        if len(left) != 2 or left[0] != a or not np.array_equal(left, np.flatnonzero(graph[:, k])):
            continue
        b = left[1]
        if np.count_nonzero(graph[b]) != 2:
            continue
        if any(cols[t][1] != 'pedestrian' or not cols[t][3] or cols[t][0] not in previous_rows for t in js):
            continue
        uid_b, cls_b = rows[b]
        require(cls_b == 'pedestrian', 'cross-class feasible edge')
        b1r_ids = [active_ids[uid_a], active_ids[uid_b]]
        by_id = {cols[t][2]: t for t in js}
        if len(by_id) != 2 or set(by_id) != set(b1r_ids):
            continue
        ordered = [by_id[t] for t in b1r_ids]
        yield dict(previous_uids=[cols[t][0] for t in ordered], current_uids=[uid_a, uid_b],
                   costs_m=[[float(costs[r, t]) for r in left] for t in ordered])


def replay(scene, tracker_type, ids_by_token=None):
    """Yield every eligible local assignment with the native solver's two links on the diagonal."""
    tracker = tracker_type(hungarian=True, max_age=3)
    tracker.reset()
    previous = None
    for i, frame in enumerate(scene['frames']):
        rows = frame['rows']
        now = frame['timestamp'] / 1e6
        dt = 0 if previous is None else now - previous
        require(previous is None or dt > 0, 'non-monotone frame times')
        tracker.rival_packet = []
        out = tracker.step_centertrack(copy.deepcopy(rows), dt)
        ids = {r['det_uid']: r['tracking_id'] for r in out if r['active'] and r['detection_name'] == 'pedestrian'}
        pedestrian_uids = {r['det_uid'] for r in rows if r['detection_name'] == 'pedestrian'}
        require(set(ids) == pedestrian_uids and len(set(ids.values())) == len(ids), 'active outputs differ')
        if ids_by_token is not None:
            token = frame['token']
            require(token not in ids_by_token, 'repeated sample token')
            ids_by_token[token] = ids
        if tracker.rival_packet:
            require(i > 0, 'nonempty scene-start cost')
            for p in _pairs(tracker.rival_packet[0], ids, prev_rows):
                yield dict(p, previous_index=i - 1, current_index=i)
        elif i > 0 and pedestrian_uids and prev_rows:
            raise ValueError('Nonempty adjacent pedestrian frames had no native Hungarian cost')
        previous, prev_rows = now, pedestrian_uids


def self_test():
    a, b = ('new-a', 'pedestrian'), ('new-b', 'pedestrian')
    c, d = ('old-a', 'pedestrian', 10, True), ('old-b', 'pedestrian', 11, True)
    prev = {'old-a', 'old-b'}
    cost = np.array([[0.8, 0.2], [0.3, 0.6]])
    run = lambda packet: list(_pairs(packet, {'new-a': 11, 'new-b': 10}, prev))
    picked = run(([a,b], [c,d], cost))
    require(len(picked) == 1 and picked[0]['previous_uids'] == ['old-b','old-a'] and
            picked[0]['costs_m'] == [[0.2,0.6],[0.8,0.3]], 'crossed-ID ordering control')
    require(not run(([a,b], [c,d], np.array([[0.8, 0.2],[1e18,0.6]]))), 'single-permutation control')
    inactive = ('older', 'pedestrian', 9, False)
    require(not run(([a,b], [c,d,inactive], np.column_stack([cost, [0.3,1e18]]))), 'third-column rival control')
    require(not run(([a,b], [c,inactive], cost)), 'previous-frame activity control')
    x = ('third','pedestrian')
    require(not run(([a,b,x], [c,d], np.vstack([cost, [0.4,1e18]]))), 'third-row rival control')
