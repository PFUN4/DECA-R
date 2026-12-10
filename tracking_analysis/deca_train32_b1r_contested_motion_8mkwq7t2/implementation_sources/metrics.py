"""Evaluate frozen pedestrian identity trajectories on TRAIN shared owner maps."""

ARMS = ('B1R', 'CARDINALITY', 'MOTION')
COMPARISONS = (('B1R','CARDINALITY'), ('B1R','MOTION'), ('CARDINALITY','MOTION'))


def check(ok, message):
    if not ok:
        raise ValueError('TRAIN ID evaluation: ' + message)


def validate(scenes, predictions, owners):
    check(set(predictions) == set(ARMS), 'arm names differ')
    seen = set()
    total = 0
    for scene in scenes:
        for frame in scene['frames']:
            token = frame['token']
            check(token not in seen and token in owners, 'unexpected or repeated labelled sample')
            seen.add(token)
            native = [r['det_uid'] for r in frame['rows'] if r['detection_name'] == 'pedestrian']
            uids = set(native)
            check(len(uids)==len(native), 'duplicate native UID')
            for arm in ARMS:
                m = predictions[arm][token]
                check(set(m)==uids, 'native population differs: '+arm+' '+token)
                check(all(v is not None and str(v) for v in m.values())
                      and len({str(v) for v in m.values()})==len(m), 'invalid or reused track ID: '+arm+' '+token)
            for key in ('owners','owners_1m'):
                labels = owners[token][key]
                check(set(labels)<=uids and len(set(labels.values()))==len(labels)
                      and None not in labels.values(), 'invalid owner map '+token)
            total += len(native)
    check(set(owners)==seen and all(set(predictions[a])==seen for a in ARMS),
          'extra or missing predictions or labels')
    return len(seen), total


def events_at(scenes, predictions, owners, key):
    events = {}
    for scene in scenes:
        last = {}
        group = ' / '.join(map(str,scene['group']))
        for f in scene['frames']:
            tok = f['token']
            labels = owners[tok][key]
            for row in f['rows']:
                if row['detection_name']!='pedestrian' or float(row['ego_range_m'])>=40.:
                    continue
                uid = row['det_uid']
                person = labels.get(uid)
                if person is None:
                    continue
                ids = tuple(str(predictions[a][tok][uid]) for a in ARMS)
                if person in last:
                    prev_uid, prev_ids = last[person]
                    check(uid not in events, 'repeated continuation endpoint')
                    events[uid] = dict(scene=scene['name'], group=group, previous_uid=prev_uid, owner=person,
                                       b1r_id=ids[0], previous_b1r_id=prev_ids[0],
                                       switched=dict(zip(ARMS,(x!=y for x,y in zip(ids,prev_ids)))))
                last[person] = uid,ids
    return events


def summarize(events):
    switches = {a:sum(int(e['switched'][a]) for e in events) for a in ARMS}
    contrasts = {}
    for baseline, candidate in COMPARISONS:
        corrected = sum(e['switched'][baseline] and not e['switched'][candidate] for e in events)
        introduced = sum(e['switched'][candidate] and not e['switched'][baseline] for e in events)
        net = corrected-introduced
        check(net==switches[baseline]-switches[candidate], 'paired count mismatch')
        contrasts[candidate+'_vs_'+baseline] = dict(corrected=corrected, introduced=introduced,
                                                    net=net, both_switched=switches[baseline]-corrected)
    return dict(counts=dict(continuations=len(events),switches=switches), contrasts=contrasts)


def scope(events,scenes):
    # Include zero-continuation scenes/groups in group counts.
    group_rows = {' / '.join(map(str,s['group'])):[] for s in scenes}
    scene_rows = {s['name']:[] for s in scenes}
    rows = list(events)
    for e in rows:
        group_rows[e['group']].append(e)
        scene_rows[e['scene']].append(e)
    result = summarize(rows)
    result['groups'] = {g:summarize(v) for g,v in sorted(group_rows.items())}
    result['scenes'] = {s:summarize(v) for s,v in sorted(scene_rows.items())}
    return result


def stable_pair(e, other):
    return other is not None and e['owner']==other['owner'] and e['previous_uid']==other['previous_uid']


def choose(radii):
    primary = radii['2m']
    beats_baseline = all(r['contrasts']['MOTION_vs_B1R']['net']>0 for r in radii.values())
    beats_geometry = all(r['contrasts']['MOTION_vs_CARDINALITY']['net']>0 for r in radii.values())
    no_group_loss = all(g['contrasts']['MOTION_vs_B1R']['net']>=0 for g in primary['groups'].values())
    take_motion = beats_baseline and beats_geometry and no_group_loss
    return dict(selected='MOTION' if take_motion else 'B1R',
                action='ADVANCE_MOTION_TO_DEV' if take_motion else 'RETAIN_B1R',
                lower_than_B1R_at_both_radii=beats_baseline, lower_than_CARDINALITY_at_both_radii=beats_geometry,
                no_recording_group_worse_than_B1R_at_2m=no_group_loss)


def evaluate(scenes,predictions,owners,saved_events=None,require_train32=True):
    frames,native_count = validate(scenes,predictions,owners)
    primary = events_at(scenes,predictions,owners,'owners')
    companion = events_at(scenes,predictions,owners,'owners_1m')
    stable = {uid:e for uid,e in primary.items() if stable_pair(e,companion.get(uid))}
    result = dict(radii={'2m':scope(primary.values(),scenes),'1m':scope(companion.values(),scenes)},
                  radius_stable=scope(stable.values(),scenes), frames=frames, native_observations=native_count)
    if saved_events is not None:
        previous = {e['uid']:e for e in saved_events}
        check(len(previous)==len(saved_events) and set(previous)==set(primary), 'census continuation endpoints differ')
        strata = {}
        for uid,e in primary.items():
            old = previous[uid]
            check(old['scene']==e['scene'] and old['owner']==e['owner'] and old['previous_uid']==e['previous_uid']
                  and str(old['chosen_id'])==e['b1r_id'] and str(old['previous_id'])==e['previous_b1r_id']
                  and old['switched']==e['switched']['B1R'] and old['radius_stable']==(uid in stable),
                  'census event changed: '+uid)
            strata.setdefault(old['category'],[]).append(e)
        result['by_original_b1r_category_2m'] = {k:summarize(v) for k,v in sorted(strata.items())}
    if require_train32:
        check(len(scenes)==32 and frames==1272 and native_count==8601 and len(primary)==5909 and
              result['radii']['2m']['counts']['switches']['B1R']==558 and len(stable)==5832 and
              result['radius_stable']['counts']['switches']['B1R']==498, 'locked TRAIN32 baseline failed to reproduce')
    result['decision'] = choose(result['radii'])
    return result


def show(result):
    for caption,r in [('2 m',result['radii']['2m']),('1 m',result['radii']['1m']),
                      ('radius-stable',result['radius_stable'])]:
        s=r['counts']
        print(caption,'| continuations',s['continuations'],'| switches',s['switches'],flush=True)
        for name,c in r['contrasts'].items():
            print(name,'| corrected',c['corrected'],'| introduced',c['introduced'],'| net prevented',c['net'],flush=True)
    for name,g in result['radii']['2m']['groups'].items():
        print('GROUP',name,'| continuations',g['counts']['continuations'],'| switches',g['counts']['switches'],flush=True)
    for cat,row in result.get('by_original_b1r_category_2m',{}).items():
        print('B1R STRATUM',cat,'| continuations',row['counts']['continuations'],'| switches',row['counts']['switches'],flush=True)
    print('TRAIN DECISION',result['decision'],flush=True)


def self_test():
    scenes = []
    pred = {arm:{} for arm in ARMS}
    owners = {}
    for name in ('a','b'):
        frames = []
        for i in range(4):
            t = name+str(i)
            ids = [t+'x',t+'y',t+'z']
            labels = dict(zip(ids,['x','y','z']))
            alt = dict(labels)
            if i==1:
                alt.pop(ids[1])
            owners[t] = dict(owners=labels,owners_1m=alt)
            frames.append(dict(token=t,rows=[dict(detection_name='pedestrian',ego_range_m=d,det_uid=u)
                                              for u,d in zip(ids,[2.,3.,40.])]))
            b = (2,1,3) if i>=1 else (1,2,3)
            card = (2,1,3) if i in (1,2) else (1,2,3)
            for a,k in zip(ARMS,(b,card,(1,2,3))):
                pred[a][t] = dict(zip(ids,k))
        scenes.append(dict(name=name,group=[name],frames=frames))
    r = evaluate(scenes,pred,owners,require_train32=False)
    assert r['radii']['2m']['counts']==dict(continuations=12,switches=dict(B1R=4,CARDINALITY=8,MOTION=0))
    assert r['radii']['1m']['counts']==dict(continuations=10,switches=dict(B1R=4,CARDINALITY=8,MOTION=0))
    assert r['radius_stable']['counts']['continuations']==8
    assert r['radii']['2m']['contrasts']['MOTION_vs_B1R']['corrected']==4
    assert r['radii']['2m']['contrasts']['CARDINALITY_vs_B1R']['introduced']==4
    assert r['decision']['selected']=='MOTION'
    # An identical score to the geometric control does not establish incremental motion value.
    tied = evaluate(scenes, dict(pred,CARDINALITY=pred['MOTION']),owners,require_train32=False)
    assert tied['decision']['selected']=='B1R' and not tied['decision']['lower_than_CARDINALITY_at_both_radii']
    return True
