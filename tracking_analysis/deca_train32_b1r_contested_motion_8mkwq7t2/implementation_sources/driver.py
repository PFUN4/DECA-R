"""Run one frozen, causal competitor against the native B1R tracker and its solver control."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import development
import metrics
import motion
import trainio


ROOT = Path('/home/local/data/friday')
CENSUS = 'deca_train32_b1r_switch_census_s4ginnlq'
CENSUS_SHA = '4f526da432ae7736df81a747843eb00426bd5546849e3e5b1538449be543e79c'
MEMBERS = ('driver', 'development', 'metrics', 'motion', 'rivals', 'trainio')


def put(path, data):
    with path.open('xb') as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def read_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('SHA256 mismatch: ' + str(path))
    return json.loads(raw)


def write_json(path, value):
    data = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)
    return put(path, (data + '\n').encode('utf-8'))


def train_predictions(scenes, trackers, output):
    ids = {arm: {} for arm in metrics.ARMS}
    supported = set()
    diagnostics = {}
    totals = {arm: Counter() for arm in metrics.ARMS}
    for i, scene in enumerate(scenes, 1):
        name = scene['name']
        diagnostics[name] = {}
        for arm in metrics.ARMS:
            rows, counts = motion.roll(scene, trackers[arm], arm,
                                       supported_uids=supported if arm == 'B1R' else None)
            if ids[arm].keys() & rows.keys():
                raise ValueError('Repeated sample token in ' + name)
            ids[arm].update(rows)
            diagnostics[name][arm] = counts
            totals[arm].update(counts)
        print('TRAIN rollout', i, '/', len(scenes), name, flush=True)
    file_pins = {}
    for arm in metrics.ARMS:
        path = output / (arm + '_train_ids.json')
        file_pins[arm] = write_json(path, ids[arm])
        ids[arm] = read_json(path, file_pins[arm])
    diag = dict(scenes=diagnostics, totals={arm: dict(totals[arm]) for arm in metrics.ARMS})
    diag_sha = write_json(output / 'rollout_diagnostics.json', diag)
    coverage_path = output / 'b1r_motion_supported_endpoints.json'
    coverage_sha = write_json(coverage_path, sorted(supported))
    lock = dict(arms=list(metrics.ARMS), prediction_sha256=file_pins, diagnostics_sha256=diag_sha,
                b1r_supported_endpoints_sha256=coverage_sha, scenes=len(scenes), frames=len(ids['B1R']))
    lock_sha = write_json(output / 'train_predictions_lock.json', lock)
    print('TRAIN predictions frozen', lock_sha, flush=True)
    print('ROLLOUT component counts', json.dumps(diag['totals'], sort_keys=True), flush=True)
    return ids, lock_sha, set(read_json(coverage_path, coverage_sha))


def main(root=ROOT):
    root = Path(root)
    metrics.self_test()
    motion.self_test()
    trackers = motion.load_trackers(root)
    scenes = trainio.load_inputs(root)
    out = Path(tempfile.mkdtemp(prefix='deca_train32_b1r_contested_motion_', dir=str(root)))
    print('OUTPUT', out, flush=True)
    src = out / 'implementation_sources'
    src.mkdir()
    source_pins = {n: put(src / (n + '.py'), (Path(__file__).parent / (n + '.py')).read_bytes())
                   for n in MEMBERS}
    ids, lock_sha, supported = train_predictions(scenes, trackers, out)
    census = read_json(root / CENSUS / 'results.json', CENSUS_SHA)
    events = read_json(root / CENSUS / 'continuation_events.json', census['event_sha256'])
    owners = trainio.load_owners(root, scenes)
    result = metrics.evaluate(scenes, ids, owners, saved_events=events)
    rivals = [e for e in events if e['category'] in
              ('feasible_track_rivals', 'feasible_detection_rivals', 'feasible_both_rivals')]
    reached = [e for e in rivals if e['uid'] in supported]
    coverage = dict(b1r_contested_continuations=len(rivals), b1r_contested_switches=sum(e['switched'] for e in rivals),
                    supported_continuations=len(reached), supported_switches=sum(e['switched'] for e in reached))
    result['coverage_on_b1r_contested_history_2m'] = coverage
    print('MOTION COVERAGE on original contested B1R decisions', coverage, flush=True)
    result.update(train_predictions_lock_sha256=lock_sha, census_sha256=CENSUS_SHA,
                  source_sha256=source_pins)
    train_sha = write_json(out / 'train_results.json', result)
    metrics.show(result)
    summary = dict(train_result_sha256=train_sha, train_decision=result['decision'], development=None)
    if result['decision']['selected'] == 'MOTION':
        print('TRAIN criterion met. Starting fixed DEV49 comparison.', flush=True)
        summary['development'] = development.run(root, out, 'MOTION')
    sha = write_json(out / 'results.json', summary)
    print('COMPLETE', out / 'results.json', 'SHA256', sha, flush=True)


if __name__ == '__main__':
    main()
