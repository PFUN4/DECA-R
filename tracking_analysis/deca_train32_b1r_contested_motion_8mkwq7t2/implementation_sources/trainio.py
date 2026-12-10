"""Read the exact 32 TRAIN scenes, all-class input rows, and separate private labels."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

TEACHERS = {
    '0000_0004':'1b44cec55151eab669f5982d997ee4862a246502fe7c98cf920983e286df78ce',
    '0005_0008':'5a952f38a3416d465cfa30f85a11f892a7dc983f0e00fe192a5e200feb03fcfd',
    '0009_0016':'14e3101e5a45f74e8e8becade84f00b4e8887a5c65b9d39d2f89899c186c526e',
    '0017_0023':'48d6cb8828a73a356e627e2e3d1c2659a2aeeff2326c92ee4f398cf3266889b6',
    '0025_0032':'cd098ead0e9d18ed8517b33462ec204343eeeba3414a63f60c0be0f6e6b2ddd8',
}
INDEX = {
    '0017_0023':('deca_primary_train_scene_gpu_cache_0017_0023_complete_index_v1',
                 'b49f7eb433dd1763f72e276aa1d7e94a8280ed19b5b26405cb1d98c262f8c2a3'),
    '0025_0032':('deca_primary_train_scene_gpu_cache_0025_0032_batch_v1',
                 '8b008dfa7655488a28291dcf35739ede7135ef947c40f1c578b265d6f69c053b'),
}


def check(ok, message):
    if not ok:
        raise ValueError('TRAIN32: ' + str(message))


def read(path, ref, lines=False):
    raw = Path(path).read_bytes()
    digest = ref['sha256'] if isinstance(ref, dict) else ref
    check(hashlib.sha256(raw).hexdigest() == digest, 'digest mismatch ' + str(path))
    return [json.loads(row) for row in raw.splitlines()] if lines else json.loads(raw)


def locks(root, suffix):
    folder = root / ('deca_primary_train_teacher_examples_' + suffix + '_v1')
    manifest = read(folder/'manifest.json', TEACHERS[suffix])
    lock = read(folder/'input_lock.json', manifest['files']['input_lock.json'])
    pop = lock['observation_population']
    check(manifest['status'] == 'PASS' and lock['owner_map'] == '2m'
          and pop['private_owners_opened'] is False and pop['population']['official_split'] == 'train'
          and pop['population']['queue_sha256'] == '8e01e6ef017016be2c110a0aaac6866971a2cc04f06b6108f3ca300bb0028558',
          'unexpected input cohort')
    return lock, pop


def legacy_frames(root, scene):
    folder = root / ('deca_primary_train_scene_gpu_cache_%04d_v1' % scene['ordinal'])
    cache = read(folder/'native_inference_cache_manifest.json', scene['input_binding']['native_cache_manifest_sha256'])
    check(cache['status'] == 'PASS' and cache['scene'] == scene['scene_name'], 'native scene identity')
    artifacts = cache['artifacts']
    meta = read(folder/'frames.jsonl', artifacts['frames.jsonl'], lines=True)
    rows = defaultdict(list)
    for row in read(folder/'accepted_detections.jsonl', artifacts['accepted_detections.jsonl'], lines=True):
        rows[row['sample_token']].append(row)
    check(set(rows) <= {f['sample_token'] for f in meta}, 'unexpected sample rows')
    return [(f, rows[f['sample_token']]) for f in meta]


def indexed_frames(rows):
    frames = []
    for rec in rows:
        meta, boxes = (rec['files'][k] for k in ('native_frame','accepted_detection_payload'))
        frame = read(meta['path'], meta)
        accepted = read(boxes['path'], boxes, lines=True)
        check(frame['sample_token'] == rec['sample_token']
              and [r['det_uid'] for r in accepted] == rec['accepted_UID_order'], 'GPU frame/index mismatch')
        frames.append((frame, accepted))
    return frames


def load_inputs(root):
    root = Path(root)
    scenes, seen, n_ped = [], set(), 0
    for suffix in TEACHERS:
        _, pop = locks(root, suffix)
        by_index = defaultdict(list)
        if suffix in INDEX:
            directory, digest = INDEX[suffix]
            frame_index = read(root/directory/'frame_source_index.json', digest)
            for f in frame_index['frames']:
                by_index[f['scene_ordinal']].append(f)
        roster = pop['population']['scenes']
        receipts = pop['scene_packet_receipts']
        check(len(roster) == len(receipts), 'receipt length')
        for spec, rec in zip(roster, receipts):
            ordinal, name = spec['ordinal'], spec['scene_name']
            check((ordinal,name) == (rec['ordinal'],rec['scene_name']), 'receipt membership')
            sequence = indexed_frames(by_index[ordinal]) if suffix in INDEX else legacy_frames(root,spec)
            frames = []
            check(len(sequence) == len(rec['frames']) and sequence, name+' frame count')
            for i, ((meta, rows), receipt) in enumerate(zip(sequence,rec['frames'])):
                token = meta['sample_token']
                ts = meta['sample_timestamp_us']
                pedestrian_ids = [r['det_uid'] for r in rows if r['detection_name']=='pedestrian']
                source_indices = [r['source_detection_index'] for r in rows]
                check(token == receipt['sample_token'] and token not in seen and meta['frame_index'] == i
                      and meta['scene_token'] == spec['scene_token'] and (not frames or ts > frames[-1]['timestamp'])
                      and source_indices == sorted(set(source_indices)) and pedestrian_ids == receipt['native_UID_order']
                      and all(r['sample_token']==token and r['det_uid']==token+':'+str(r['source_detection_index'])
                              for r in rows), 'frame/UID order ' + name + str(i))
                seen.add(token)
                n_ped += len(pedestrian_ids)
                frames.append({'token':token,'timestamp':ts,'frame_index':i,'rows':rows})
            scenes.append({'name':name,'ordinal':ordinal,'scene_token':spec['scene_token'],
                           'group':sequence[0][0]['coarse_recording_key'],'frames':frames})
        print('Bound TRAIN inputs',suffix,flush=True)
    check([s['ordinal'] for s in scenes]==list(range(24))+list(range(25,33))
          and len(seen)==1272 and n_ped==8601, 'complete frozen TRAIN32 coverage')
    return scenes


def extract_owners(scene, side, lock_pin):
    frames = scene['frames']
    tokens = [f['token'] for f in frames]
    uids = [r['det_uid'] for f in frames for r in f['rows'] if r['detection_name']=='pedestrian']
    check(side['status']=='PASS' and side['official_split']=='train' and side['population_lock_sha256']==lock_pin
          and side['native_UID_order']==uids and side['primary_radius_m']==2 and side['companion_radius_m']==1,
          'private scope/UIDs '+scene['name'])
    labels = {t:{'owners':{},'owners_1m':{}} for t in tokens}
    for radius, dest in [('2m','owners'),('1m','owners_1m')]:
        result = side['radii'][radius]
        dr = result['detection_rows']
        check([r['det_uid'] for r in dr]==uids and [r['sample_token'] for r in result['frame_summaries']]==tokens,
              'target ordering '+radius)
        for r in dr:
            token, uid, owner = r['sample_token'], r['det_uid'], r['GT_instance_token']
            check(uid.split(':',1)[0]==token and (r['status']=='matched') == (owner is not None)
                  and r['provisional_training_owner_id']==(owner or 'NONE'), 'target status '+uid)
            if owner is not None:
                labels[token][dest][uid] = owner
        for by_radius in labels.values():
            owners = list(by_radius[dest].values())
            check(len(set(owners))==len(owners), 'duplicate instance within frame')
    return labels


def load_owners(root, scenes):
    root = Path(root)
    labels = {}
    for suffix in TEACHERS:
        lock, pop = locks(root,suffix)
        folder = root / ('deca_primary_train_private_targets_' + suffix + '_v1')
        manifest = read(folder/'manifest.json',lock['target_manifest_sha256'])
        files = manifest['files']
        lock_pin = manifest['population_lock_sha256']
        meta = read(folder/'population_lock.json',lock_pin)
        check(manifest['status']=='PASS' and meta['population']==pop['population']
              and meta['primary_gate_m']==2 and meta['companion_gate_m']==1, 'private roster')
        first, last = map(int,suffix.split('_'))
        batch = [s for s in scenes if first<=s['ordinal']<=last]
        check([f['token'] for s in batch for f in s['frames']]==meta['sample_tokens'], 'private scene membership')
        for scene in batch:
            rel = 'supervision_private/'+scene['name']+'/provisional_owner_targets.json'
            side = read(folder/rel, files[rel])
            labels.update(extract_owners(scene,side,lock_pin))
    return labels


def load(root):
    scenes = load_inputs(root)
    labels = load_owners(root,scenes)
    for scene in scenes:
        for frame in scene['frames']:
            frame.update(labels[frame['token']])
    return scenes
