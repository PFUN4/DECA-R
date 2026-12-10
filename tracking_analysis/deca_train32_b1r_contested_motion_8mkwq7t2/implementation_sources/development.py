"""Paired DEV49 scoring for the challenger selected on TRAIN."""
import hashlib
import json
import sys
import types
from pathlib import Path

EVAL = 'deca_development_paired_identity_evaluation_0000_0048_v1'
PILOT = 'deca_train32_dev49_temporal_pilot_v1_a3e634b5b298'
NATIVE = 'deca_native_comparison_dev49_5w9_5b23'
LOCK = 'b94f331d62a2ac81d4d6fc2f89f4fc77215ac52a290b1dcc5fc12a84056dc2f7'
SCORER = 'f5dd672dfcc3ed4b89f53147a4de33fc4ee8221ff207b93a897ff5e00bf0704c'
RESULT = '54a8c2a0acbc6ea06776a992171591e7b924305c7bd3e8b222520c495be2064d'
INDEX = '817055de6692c84a4362037e1e53dff017d0071f1788b58861a5d62ff29b518a'
FROZEN = {'2': (886, 75.0038, 74.7949, 9140, 8439), '1': (801, 75.3204, 73.4261, 9069, 8373)}


def check(ok, message):
    if not ok:
        raise ValueError('DEV49: ' + message)


def checked(path, pin):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == pin, 'digest mismatch ' + str(path))
    return data


def save(path, value):
    data = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
    with path.open('xb') as stream:
        stream.write(data)
    pin = hashlib.sha256(data).hexdigest()
    checked(path, pin)
    return pin


def module(name, path, pin):
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(checked(path, pin), str(path), 'exec'), vars(mod))
    return mod


def check_partition(spec, current, archived):
    """Use a scene-wide bijection so renumbering is immaterial and splits or mergers fail."""
    forward, inverse = {}, {}
    for frame in spec['frames']:
        token = frame['sample_token']
        a, b = current[token], archived[token]
        check(len(a) == len(b), 'archived B1R frame size differs: ' + token)
        for left, right in zip(a, b):
            old, new = right['tracking_id'], left['tracking_id']
            check(dict(right, tracking_id=new) == left, 'archived B1R emission differs: ' + token)
            check(forward.setdefault(old, new) == new and inverse.setdefault(new, old) == old,
                  'archived B1R identity partition differs: ' + token)


def make_scene(spec, index, f0):
    frames = []
    for f in spec['frames']:
        t = f['sample_token']
        ref = index[t]['files']['accepted_detection_payload']
        rows = [json.loads(line) for line in checked(Path(ref['path']), ref['sha256']).splitlines()]
        order = [r['det_uid'] for r in rows]
        check(order == index[t]['accepted_UID_order'] and len(order) == len(set(order)), 'accepted UIDs: ' + t)
        peds = [r for r in rows if r['detection_name'] == 'pedestrian']
        check(len(peds) == len(f0[t]), 'pedestrian count: ' + t)
        for p, r in zip(f0[t], peds):
            check(p['sample_token'] == r['sample_token'] == t and p['tracking_score'] == r['detection_score']
                  and all(p[k] == r[k] for k in ('translation', 'rotation', 'velocity', 'size')),
                  'native emission differs: ' + t)
        frames.append(dict(token=t, timestamp=f['sample_timestamp_us'], rows=rows))
    return dict(name=spec['scene_name'], frames=frames)


def predictions(scene, spec, assignments, arm, f0):
    output = {}
    for f in scene['frames']:
        token = f['token']
        ids = assignments[token]
        uids = [r['det_uid'] for r in f['rows'] if r['detection_name'] == 'pedestrian']
        check(set(uids) == set(ids) and len(uids) == len(set(ids.values())), 'active assignments: ' + token)
        output[token] = [dict(row, tracking_id='%s:%s:%s' % (arm, spec['scene_token'], ids[uid]))
                         for row, uid in zip(f0[token], uids)]
    return output


def contrasts(scores):
    by_pair = {}
    for pair, events in scores['paired_switches']['all'].items():
        by_pair[pair] = dict(left_switches=events['left_switches'], right_switches=events['right_switches'],
                             corrected=events['baseline_switch_corrected'], introduced=events['new_switch_introduced'],
                             net_prevented=events['net_switches_prevented'])
    return by_pair


def decide(by_radius, without_dominant):
    checks = {
        'fewer_switches_vs_B1R_at_2m_and_1m': all(r['contrasts']['MOTION_vs_B1R']['net_prevented'] > 0 for r in by_radius.values()),
        'higher_AssA_C_vs_B1R_at_2m_and_1m': all(r['metrics']['MOTION']['AssA_C'] > r['metrics']['B1R']['AssA_C'] for r in by_radius.values()),
        'IDF1_C_at_least_B1R_at_2m': by_radius['2']['metrics']['MOTION']['IDF1_C'] >= by_radius['2']['metrics']['B1R']['IDF1_C'],
        'fewer_switches_vs_B1R_outside_dominant_at_2m': without_dominant['MOTION_vs_B1R']['net_prevented'] > 0,
        'fewer_switches_vs_CARDINALITY_at_2m': by_radius['2']['contrasts']['MOTION_vs_CARDINALITY']['net_prevented'] > 0,
    }
    return dict(action='MOTION_PASSES_DEV_PILOT' if all(checks.values()) else 'RETAIN_B1R', checks=checks)


def summarize(result, winner, verify=True):
    by_radius = {}
    for radius, row in result['pooled'].items():
        counts = row['shared_counts']
        metrics = row['metrics']
        comparisons = contrasts(row)
        if verify:
            n, assa, idf1, tp, cont = FROZEN[radius]
            check(comparisons['MOTION_vs_B1R']['left_switches'] == n and abs(metrics['B1R']['AssA_C'] * 100 - assa) <= 0.000051
                  and abs(metrics['B1R']['IDF1_C'] * 100 - idf1) <= 0.000051
                  and counts['matched'] == tp and counts['continuations'] == cont
                  and counts['eligible_gt'] == 10181 and counts['predictions_in_range'] == 11882,
                  'historical native B1R result differs at ' + radius + ' m')
        by_radius[radius] = dict(contrasts=comparisons, metrics=metrics, shared_counts=counts)
    groups = [dict(group=g['group'], scenes=g['scenes'], contrasts=contrasts(g['scores']['2']))
              for g in result['groups']]
    without = contrasts(result['without_dominant']['2'])
    return dict(winner_on_train=winner, by_radius=by_radius, groups_at_2m=groups,
                excluded_group=result['excluded_group'], without_dominant_at_2m=without,
                decision=decide(by_radius, without))


def run(root, output, winner):
    import motion
    root = Path(root)
    store = Path(output) / 'development'
    check(winner == 'MOTION', 'TRAIN did not select the motion challenger')
    store.mkdir()
    ev = root / EVAL
    pins = json.loads(checked(ev / 'pre_label_lock.json', LOCK))['code_sha256']
    helpers = {n: module(n, ev / 'implementation_sources' / (n + '.py'), pins[n + '.py'])
               for n in ('inputs', 'te_provider', 'scoring', 'trackmetrics', 'truth')}
    report = module('dev_native_report', root / PILOT / 'implementation_sources/report.py', SCORER)
    bundle = helpers['inputs'].bind(root)
    f0 = bundle['predictions']['F0']
    archived_raw = (root / NATIVE / 'B1R.json').read_bytes()
    archived_sha = hashlib.sha256(archived_raw).hexdigest()
    archived = json.loads(archived_raw)
    del archived_raw
    entries = json.loads(checked(root / 'deca_development_gpu_cache_0000_0048_v1/frame_source_index.json', INDEX))['frames']
    index = {f['sample_token']: f for f in entries}
    check(len(index) == len(entries) == 1967 and f0.keys() == archived.keys() == index.keys(), 'frame population')
    run_arms = ('B1R', 'CARDINALITY', 'MOTION')
    arms = {'F0': f0}
    arms.update({a: {} for a in run_arms})
    trackers = motion.load_trackers(root)
    for spec in bundle['scenes']:
        scene = make_scene(spec, index, f0)
        for arm in run_arms:
            assignments, _ = motion.roll(scene, trackers[arm], arm)
            arms[arm].update(predictions(scene, spec, assignments, arm, f0))
        check_partition(spec, arms['B1R'], archived)
        print('DEV rollout', spec['ordinal'] + 1, '/49', spec['scene_name'], flush=True)
    file_pins = {}
    for arm in run_arms:
        path = store / (arm + '.json')
        file_pins[arm] = save(path, arms[arm])
        arms[arm] = json.loads(checked(path, file_pins[arm]))
    lock = dict(winner_on_train=winner, source_index_sha256=INDEX, archived_B1R_sha256=archived_sha,
                predictions_sha256=file_pins, frames=len(f0), scenes=len(bundle['scenes']))
    lock_sha = save(store / 'predictions_lock.json', lock)
    print('DEV49 B1R, CARDINALITY and MOTION predictions frozen', lock_sha, flush=True)
    gt = helpers['truth'].load(root, bundle)
    original = json.loads(checked(ev / 'results.json', RESULT))
    result = report.evaluate(bundle['scenes'], gt['scenes'], arms, helpers['scoring'], helpers['trackmetrics'], saved=original)
    summary = summarize(result, winner)
    result['decision'] = summary['decision']
    result['predictions_lock_sha256'] = lock_sha
    summary['results_sha256'] = save(store / 'results.json', result)
    save(store / 'summary.json', summary)
    for radius, row in summary['by_radius'].items():
        for pair in ('CARDINALITY_vs_B1R', 'MOTION_vs_B1R', 'MOTION_vs_CARDINALITY'):
            print('DEV', radius, 'm', pair, row['contrasts'][pair], flush=True)
        print('DEV', radius, 'm metrics', json.dumps(row['metrics'], sort_keys=True), flush=True)
    for group in summary['groups_at_2m']:
        print('DEV 2 m', group['group'], 'MOTION_vs_B1R', group['contrasts']['MOTION_vs_B1R'], flush=True)
    print('DEV 2 m WITHOUT', summary['excluded_group'], summary['without_dominant_at_2m']['MOTION_vs_B1R'], flush=True)
    print('DEV49 decision', json.dumps(summary['decision'], sort_keys=True), flush=True)
    return summary
