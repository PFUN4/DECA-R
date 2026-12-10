"""Causal, frozen-detection pedestrian matching controls on B1R's native gate."""
import ast
from collections import Counter
import copy
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import rivals

RELEASE_SHA = '5e47c0185a1692bc3e34f49e9f3e5b9b3bb4b0a083a25dc88392667bcf81bc0b'
MODES = ('B1R','CARDINALITY','MOTION')


def check(value, message):
    if not value:
        raise ValueError('B1R component experiment: ' + message)


def components(allowed):
    """Yield connected row and column indices, sorted in the original native order."""
    seen = set()
    for i in range(allowed.shape[0]):
        if i in seen or not allowed[i].any():
            continue
        rows, cols, frontier = set(), set(), {i}
        while frontier:
            rows.update(frontier)
            new_cols = set(np.flatnonzero(allowed[list(frontier)].any(axis=0))) - cols
            if not new_cols:
                break
            cols.update(new_cols)
            frontier = set(np.flatnonzero(allowed[:,list(new_cols)].any(axis=1))) - rows
        seen.update(rows)
        yield sorted(rows), sorted(cols)


def optimal(allowed, scores, preferred):
    """First maximize retained feasible links, then minimize their summed residual."""
    k = min(allowed.shape)
    feasible = scores[allowed]
    check(k > 0 and feasible.size and np.isfinite(feasible).all() and (feasible >= 0.).all(),
          'invalid secondary costs')
    # Every rectangular completion has k entries. One extra forbidden edge costs
    # more than the largest possible sum of all k feasible terms combined.
    penalty = (k+1.)*(1.+float(feasible.max()))
    rr,cc = linear_sum_assignment(np.where(allowed,scores,penalty))
    selected = {(int(i),int(j)) for i,j in zip(rr,cc) if allowed[i,j]}
    if len(preferred)==len(selected):
        objective = math.fsum(float(scores[i,j]) for i,j in selected)
        old = math.fsum(float(scores[i,j]) for i,j in preferred)
        if abs(old-objective) <= 1.e-12*max(1.,abs(objective)):
            return preferred
    return selected


def forward_scores(tracker, rows, ri, cj, backward):
    """Forward displacement from two consecutive, actual centers assigned by this arm."""
    targets = np.asarray([rows[i]['translation'][:2] for i in ri],dtype=np.float64)
    predictions = []
    for j in cj:
        old = tracker.tracks[j]
        history = tracker.observations.get(str(old['tracking_id']), ())
        if not old['active'] or len(history) != 2:
            return None
        (t0,p0),(t1,p1) = history
        horizon = tracker.timestamp_us-t1
        if t1 != tracker.prev_timestamp_us or not (t0<t1<tracker.timestamp_us):
            return None
        predictions.append(p1 + (p1-p0)*(horizon/float(t1-t0)))
    residual = np.linalg.norm(targets[:,None,:]-np.asarray(predictions)[None,:,:],axis=2)
    return .5*(backward + residual)


def choose(tracker, rows, raw_cost, native_matches):
    """Replace feasible pedestrian matches only inside nontrivial competing components."""
    cost = np.asarray(raw_cost,dtype=np.float64)
    check(cost.shape == (len(rows),len(tracker.tracks)) and np.isfinite(cost).all(), 'native cost axes')
    original = {(int(i),int(j)) for i,j in native_matches}
    allowed = cost < 1.e16
    active_pairs = {(i,j) for i,j in original if allowed[i,j]}
    final = set(active_pairs)
    pi = [i for i,row in enumerate(rows) if row['detection_name']=='pedestrian']
    pj = [j for j,tr in enumerate(tracker.tracks) if tr['detection_name']=='pedestrian']
    if not pi or not pj:
        return native_matches
    local_graph = allowed[np.ix_(pi,pj)]
    for ci,cj in components(local_graph):
        if len(ci)==len(cj)==1:
            continue
        ri = [pi[i] for i in ci]
        rj = [pj[j] for j in cj]
        a = allowed[np.ix_(ri,rj)]
        score = cost[np.ix_(ri,rj)]
        old = {(i,j) for i,row in enumerate(ri) for j,col in enumerate(rj) if (row,col) in active_pairs}
        card = optimal(a,score,old)
        tracker.stats['contested_components'] += 1
        if card != old:
            tracker.stats['cardinality_control_changes_vs_native_on_own_state'] += 1
        selected = card
        if tracker.mode == 'MOTION':
            biased = forward_scores(tracker,rows,ri,rj,score)
            if biased is not None:
                tracker.stats['motion_supported_components'] += 1
                selected = optimal(a,biased,card)
                if selected != card:
                    tracker.stats['motion_changes_vs_control_on_own_state'] += 1
        if selected != old:
            final.difference_update((ri[i],rj[j]) for i,j in old)
            final.update((ri[i],rj[j]) for i,j in selected)
    if final == active_pairs:
        return native_matches
    # Native rejected provisional pairs are retained if still unoccupied.
    # Other unpaired rows/columns go through native birth/age/retention logic.
    taken_rows = {i for i,j in final}
    taken_cols = {j for i,j in final}
    check(len(taken_rows)==len(final)==len(taken_cols),'reused row or track')
    final.update((i,j) for i,j in original-active_pairs if i not in taken_rows and j not in taken_cols)
    return np.asarray(sorted(final),dtype=np.int64).reshape(-1,2)


def clone_step(native, base):
    tree = ast.parse(native)
    step, = [node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='step_centertrack']
    rejected = ast.parse('unmatched_dets.append(m[0])').body[0]
    edits = [(node.body,n) for node in ast.walk(step) if isinstance(node,ast.If)
             for n,line in enumerate(node.body) if ast.dump(line)==ast.dump(rejected)]
    check(len(edits)==1, 'unknown native rejected-pair retention block')
    lines,idx = edits[0]
    lines.insert(idx+1,ast.copy_location(ast.parse('unmatched_tracks.append(m[1])').body[0],lines[idx]))
    # All provisional pairs are available before construction of the unmatched
    # lists. Existing source drives the complete remainder of the time step.
    edits = [(node.body,n) for node in ast.walk(step) if isinstance(getattr(node,'body',None), list)
             for n,line in enumerate(node.body) if isinstance(line,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='unmatched_dets' for t in line.targets)]
    check(len(edits)==1,'unexpected native unmatched detection construction')
    lines,idx = edits[0]
    hook = ast.parse('if len(results) and len(self.tracks):\n    matched_indices = _component_assignment(self, results, dist, matched_indices)').body[0]
    lines.insert(idx,ast.copy_location(hook,lines[idx]))
    env = dict(base.step_centertrack.__globals__,_component_assignment=choose)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[step],type_ignores=[])),
                 '<B1R contested-pedestrian variant>','exec'),env)
    return type('B1RCompetingComponents',(base,),{'step_centertrack':env['step_centertrack']})


def load_trackers(root):
    base = rivals.load_tracker(root)
    raw = (Path(root)/'PCP-MV/tools/nusc_tracking/pub_tracker.py').read_bytes()
    check(hashlib.sha256(raw).hexdigest()==RELEASE_SHA,'tracker source mismatch')
    variant = clone_step(raw,base)
    trackers = {'B1R':base,'CARDINALITY':variant,'MOTION':variant}
    # Exercise both original and edited native lifecycle paths before real data.
    scene = {'frames': []}
    for ix, centers in enumerate(((0.,.7),(.1,.6),(.2,.5),(),(.2,.5))):
        token = 'control-%d' % ix
        rows = [dict(det_uid='%s-%d' % (token,j), sample_token=token,
                     detection_name='pedestrian', translation=[x,0.,0.],
                     detection_score=.99, velocity=[0.,0.], rotation=[1.,0.,0.,0.],
                     size=[.6,.6,1.7]) for j,x in enumerate(centers)]
        scene['frames'].append(dict(token=token,timestamp=1000000 + ix*500000,rows=rows))
    coverage = set()
    native, _ = roll(scene,base,'B1R', supported_uids=coverage)
    check(coverage=={'control-2-0','control-2-1'},'two-center native coverage')
    for mode in ('CARDINALITY','MOTION'):
        ids, counts = roll(scene,variant,mode)
        check(ids==native and counts.get('contested_components',0)>=2,
              'native chronological component control: '+mode)
        if mode == 'MOTION':
            check(counts.get('motion_supported_components')==1,
                  'two-center support or observed gap control')
    return trackers


def record_supported(tracker, target):
    # The native callback copied axes and activity before B1R updated its tracks.
    if not tracker.rival_packet:
        return
    rows, cols, cost = tracker.rival_packet[0]
    pi = [i for i, (_, cls) in enumerate(rows) if cls == 'pedestrian']
    pj = [j for j, (_, cls, _, _) in enumerate(cols) if cls == 'pedestrian']
    mask = np.asarray(cost)[np.ix_(pi, pj)] < 1.e16
    for ci, cj in components(mask):
        if len(ci) == len(cj) == 1:
            continue
        supported = True
        for j in cj:
            _, _, ident, active = cols[pj[j]]
            hist = tracker.observations.get(str(ident), ())
            if not active or len(hist) != 2:
                supported = False
                break
            t0, t1 = hist[0][0], hist[1][0]
            if t1 != tracker.prev_timestamp_us or not t0 < t1 < tracker.timestamp_us:
                supported = False
                break
        if supported:
            target.update(rows[pi[i]][0] for i in ci)


def roll(scene, tracker_type, arm, supported_uids=None):
    check(arm in MODES,'unknown mode')
    tr = tracker_type(hungarian=True,max_age=3)
    tr.reset()
    tr.mode = arm
    tr.stats = Counter()
    tr.observations = {}
    tr.prev_timestamp_us = None
    ids = {}
    for frame in scene['frames']:
        token,rows = frame['token'],frame['rows']
        tr.timestamp_us = frame['timestamp']
        now = tr.timestamp_us/1.e6
        dt = 0. if tr.prev_timestamp_us is None else now - tr.prev_timestamp_us/1.e6
        check(tr.prev_timestamp_us is None or dt>0.,'non-monotone timestamps')
        tr.rival_packet = []
        out = tr.step_centertrack(copy.deepcopy(rows),dt)
        if supported_uids is not None:
            check(arm == 'B1R', 'native history coverage needs B1R')
            record_supported(tr, supported_uids)
        actual = {row['det_uid']:str(row['tracking_id']) for row in out
                  if row['active'] and row['detection_name']=='pedestrian'}
        expected = [r for r in rows if r['detection_name']=='pedestrian']
        check(set(actual)=={r['det_uid'] for r in expected} and len(set(actual.values()))==len(expected),
              'active output identities differ')
        check(token not in ids,'duplicated sample')
        ids[token] = actual
        latest = {}
        for r in expected:
            ident = actual[r['det_uid']]
            hist = tr.observations.get(ident,())
            obs = (tr.timestamp_us,np.asarray(r['translation'][:2],dtype=np.float64))
            latest[ident] = hist[-1:] + (obs,)
        # Any gap clears observed velocity support. State/lifecycle is still native.
        tr.observations = latest
        tr.prev_timestamp_us = tr.timestamp_us
    return ids, dict(tr.stats)


def self_test():
    graph=np.array([[True,True],[True,False]])
    scores=np.array([[.01,.99],[.99,1.e18]])
    assert optimal(graph,scores,{(0,0)})=={(0,1),(1,0)}
    assert optimal(np.ones((2,2),bool),np.zeros((2,2)),{(0,1),(1,0)})=={(0,1),(1,0)}
    assert list(components(np.array([[1,1,0],[0,1,0],[0,0,1]],bool)))==[([0,1],[0,1]),([2],[2])]
    class Fake: pass
    t=Fake()
    t.mode='MOTION'
    t.tracks=[dict(detection_name='pedestrian',tracking_id=k,active=True) for k in (1,2)]
    t.observations={str(k):((0,np.array([x,0.])),(500000,np.array([l,0.]))) for k,x,l in [(1,1.0,.65),(2,0.,.35)]}
    t.prev_timestamp_us=500000
    t.timestamp_us=1000000
    t.stats=Counter()
    rows=[dict(detection_name='pedestrian',translation=[x,0.,0.]) for x in (.7,.3)]
    native=np.array([[0,0],[1,1]])
    both=np.array([[.40,.46],[.46,.40]])
    assert choose(t,rows,both,native).tolist()==[[0,1],[1,0]]
    t.observations.pop('2')
    assert np.array_equal(choose(t,rows,both,native),native)
    # An extra car and isolated pedestrian must keep their native association.
    t.observations['2']=((0,np.array([0.,0.])),(500000,np.array([.35,0.])))
    t.tracks.extend([dict(detection_name=name,tracking_id=k,active=True)
                     for name,k in [('car',3),('pedestrian',4)]])
    rows.extend([dict(detection_name=name,translation=[8.,0.,0.]) for name in ('car','pedestrian')])
    mixed=np.full((4,4),1.e18)
    mixed[:2,:2]=both
    mixed[2,2]=mixed[3,3]=.2
    assert choose(t,rows,mixed,np.array([(k,k) for k in range(4)])).tolist()==[
        [0,1],[1,0],[2,2],[3,3]]
    # A rectangular choice may reassign a previously unmatched row.
    rectangular=np.array([[.6,1.e18],[.2,.4],[1.e18,.7]])
    assert optimal(rectangular<1.e16,rectangular,{(0,0),(1,1)})=={(1,0),(2,1)}
    return True
