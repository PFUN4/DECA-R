"""Fragment linker, no GT (NOTES.md section 12). Offline post-processing of the BASE pedestrian tracks (greedy tracker,
nuScenes val). For every pair (X ends, Y starts later in the same scene, gap g = empty frames between, 0 <= g <= GMAX):
    d = || p_Y,first - (p_X,last + 0.5 (v_X,last + v_Y,first) dt) ||      (constant-velocity miss distance)
A pair is admissible if d <= DELTA * sqrt(1 + g); cost = d / (DELTA * sqrt(1 + g)). Hungarian per scene picks at most one
successor per track end and one predecessor per track start; chains of links get one ID. Boxes and scores are unchanged.
Grid: GMAX in {3, 6, 10} x DELTA in {0.5, 1.0, 1.5, 2.0} m. Each config is evaluated with the nuScenes devkit restricted to
EVEN scenes; the best AMOTA there is chosen and then reported on ODD (held-out) scenes and on full val.
GT owners (pedestrian within 2 m, Hungarian) are used only to report join precision.
Usage: run.py                      -> whole experiment
       run.py eval ARM SUBSET      -> devkit eval of OUT/ARM/tracking_result.json on SUBSET in {even, odd, all}"""
import json, sys, subprocess, itertools, os
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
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
ROOT = _root(); OUT = _out('deca_ped_fragment_linker_v1')
CEIL = ROOT/'deca_ped_tracking_ceiling_v1'; FRAG = ROOT/'deca_ped_fragment_oracle_v1'
DATA = str(ROOT/'PCP-MV/data/nuscenes')
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
scene_of, pos, ts, sid = {}, {}, {}, -1
for f in frames:
    if f['first']: sid += 1; k = 0
    scene_of[f['token']] = sid; pos[f['token']] = k; ts[f['token']] = f['timestamp']; k += 1

def evaluate(arm, subset):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    src = (CEIL/'BASE' if arm == 'BASE' else OUT/arm)/'tracking_result.json'
    outdir = OUT/arm/subset; outdir.mkdir(parents=True, exist_ok=True)
    ev = TrackingEval(config=cfg, result_path=str(src), eval_set='val', output_dir=str(outdir), verbose=True,
                      nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    if subset != 'all':
        want = 0 if subset == 'even' else 1
        def idx(scene_tracks):
            for boxes in list(scene_tracks.values()):
                for b in boxes:
                    if b.sample_token in scene_of: return scene_of[b.sample_token]
            return None
        keep = set()
        for st in set(ev.tracks_gt) | set(ev.tracks_pred):
            i = idx(ev.tracks_gt.get(st, {})) if st in ev.tracks_gt else None
            if i is None and st in ev.tracks_pred: i = idx(ev.tracks_pred[st])
            if i is not None and i % 2 == want: keep.add(st)
        ev.tracks_gt = {k: v for k, v in ev.tracks_gt.items() if k in keep}
        ev.tracks_pred = {k: v for k, v in ev.tracks_pred.items() if k in keep}
        print('SUBSET', subset, 'scenes', len(keep), flush=True)
    ev.main(render_curves=False)
if len(sys.argv) == 4 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2], sys.argv[3]); sys.exit()

base = json.load(open(CEIL/'BASE/tracking_result.json'))
tracks = defaultdict(list)                       # (scene, tid) -> sorted [(frame, time, token, row)]
for t, rows in base['results'].items():
    for i, r in enumerate(rows):
        tracks[scene_of[t], str(r['tracking_id'])].append((pos[t], ts[t], t, i))
for v in tracks.values(): v.sort()
def box(o): r = base['results'][o[2]][o[3]]; return np.array(r['translation'][:2]), np.array(r['velocity'][:2])

by_scene = defaultdict(list)
for k in tracks: by_scene[k[0]].append(k)

def link(gmax, delta):
    label, links = {k: '%s' % k[1] for k in tracks}, []
    for s, ks in by_scene.items():
        ends = [(k, tracks[k][-1]) for k in ks]; starts = [(k, tracks[k][0]) for k in ks]
        C = np.full((len(ends), len(starts)), 1e6)
        for a, (kx, ox) in enumerate(ends):
            px, vx = box(ox)
            for b, (ky, oy) in enumerate(starts):
                g = oy[0] - ox[0] - 1
                if kx == ky or g < 0 or g > gmax: continue
                py, vy = box(oy)
                d = np.linalg.norm(py - (px + 0.5*(vx+vy)*(oy[1]-ox[1])))
                thr = delta*np.sqrt(1+g)
                if d <= thr: C[a, b] = d/thr
        if not np.isfinite(C).all() or C.size == 0: pass
        succ = {}
        if C.size:
            for a, b in zip(*linear_sum_assignment(C)):
                if C[a, b] < 1e6: succ[ends[a][0]] = starts[b][0]; links.append((ends[a][0], starts[b][0], starts[b][1][0]-ends[a][1][0]-1))
        has_pred = set(succ.values())
        for k in ks:
            if k in has_pred: continue
            root, cur = label[k], k
            while cur in succ: cur = succ[cur]; label[cur] = root
    return label, links

def write(arm, label):
    res = {t: [dict(r) for r in rows] for t, rows in base['results'].items()}
    for k, obs in tracks.items():
        for o in obs: res[o[2]][o[3]]['tracking_id'] = label[k]
    (OUT/arm).mkdir(exist_ok=True)
    json.dump(dict(results=res, meta=base['meta']), open(OUT/arm/'tracking_result.json', 'w'))

def run_evals(jobs, par=4):
    """jobs: list of (arm, subset); at most `par` at once (workspace has a 50 GB memory limit)."""
    pending, live, codes = list(jobs), [], {}
    while pending or live:
        while pending and len(live) < par:
            a, s = pending.pop(0); (OUT/a/s).mkdir(parents=True, exist_ok=True)
            live.append(((a, s), subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a, s],
                         stdout=open(OUT/a/s/'eval.log', 'w'), stderr=subprocess.STDOUT)))
        live[0][1].wait(); codes[live[0][0]] = live[0][1].returncode; live.pop(0)
    bad = {k: c for k, c in codes.items() if c != 0}
    assert not bad, 'evaluation failed: %s' % bad
def metrics(a, s):
    m = json.load(open(OUT/a/s/'metrics_summary.json'))['label_metrics']
    return {k: m[k]['pedestrian'] for k in ['amota', 'amotp', 'recall', 'motar', 'mota', 'ids', 'frag', 'tp', 'fp', 'fn']}
def fmt(m): return '  '.join('%s %.4g' % (k, v) for k, v in m.items())

# ---- GT owners, for join precision only
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt
from nuscenes.eval.tracking.data_classes import TrackingBox
config_factory('tracking_nips_2019')
nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
gt = load_gt(nusc, 'val', TrackingBox, verbose=False); del nusc
owner = {}
for t, rows in base['results'].items():
    g = [b for b in gt[t] if b.tracking_name == 'pedestrian']
    if rows and g:
        P = np.array([r['translation'][:2] for r in rows]); G = np.array([b.translation[:2] for b in g])
        D = np.linalg.norm(P[:, None]-G[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[i, j] <= 2.: owner[t, i] = g[j].tracking_id
del gt
major = {}
for k, obs in tracks.items():
    c = Counter(owner[o[2], o[3]] for o in obs if (o[2], o[3]) in owner)
    major[k] = c.most_common(1)[0][0] if c else None

stats, arms = {}, []
for gmax, delta in itertools.product((3, 6, 10), (0.5, 1.0, 1.5, 2.0)):
    arm = 'G%d_D%g' % (gmax, delta); label, links = link(gmax, delta); write(arm, label); arms.append(arm)
    ok = sum(1 for x, y, g in links if major[x] is not None and major[x] == major[y])
    bad = sum(1 for x, y, g in links if major[x] is not None and major[y] is not None and major[x] != major[y])
    gaps = Counter(min(g, 11) for _, _, g in links)
    stats[arm] = dict(links=len(links), same_person=ok, different_person=bad, other=len(links)-ok-bad,
                      gaps={str(k): v for k, v in sorted(gaps.items())})
    print('LINKS %-10s %s' % (arm, json.dumps(stats[arm])), flush=True)

run_evals([('BASE', 'even'), ('BASE', 'odd')] + [(a, 'even') for a in arms])
res = {'BASE': {'even': metrics('BASE', 'even'), 'odd': metrics('BASE', 'odd')}}
for a in arms:
    res[a] = {'even': metrics(a, 'even')}; print('EVEN %-10s %s' % (a, fmt(res[a]['even'])), flush=True)
chosen = max(arms, key=lambda a: res[a]['even']['amota'])
print('CHOSEN (even AMOTA)', chosen, flush=True)
run_evals([(chosen, 'odd'), (chosen, 'all')])
res[chosen]['odd'] = metrics(chosen, 'odd'); res[chosen]['all'] = metrics(chosen, 'all')
for a, s in (('BASE', 'even'), (chosen, 'even'), ('BASE', 'odd'), (chosen, 'odd'), (chosen, 'all')):
    print('%-5s %-10s %s' % (s, a, fmt(res[a][s])), flush=True)
json.dump(dict(chosen=chosen, links=stats, metrics=res), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
