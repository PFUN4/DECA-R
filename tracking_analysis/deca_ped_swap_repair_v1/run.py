"""Oracle-free, look-ahead swap repair on the BASE pedestrian tracks (greedy tracker, nuScenes val).
Idea (NOTES.md section 9): a short neighbour swap A->B->A is easy to see once both tracks continue. For every pair of
tracks that are alive together and come within GATE m of each other, try exchanging their boxes over a window of
frames [s, e] (e - s < L, or the whole tail from s). Accept the exchange that most lowers the summed constant-velocity
motion residual of the two tracks, if the drop exceeds TAU metres. Repeat greedily per scene until nothing qualifies.
No GT is used by the repair. GT owners (pedestrian within 2 m, Hungarian per sample) are used only to score it:
  owner switches = consecutive owned boxes in one track with different owners (lower is better).
Config selection uses EVEN scenes only; ODD scenes are held out. The chosen and neighbouring configs are then
evaluated with the nuScenes devkit on full val (pedestrian only)."""
import json, sys, subprocess, itertools
from collections import defaultdict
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
ROOT = _root(); OUT = _out('deca_ped_swap_repair_v1')
CEIL = ROOT/'deca_ped_tracking_ceiling_v1'; FRAG = ROOT/'deca_ped_fragment_oracle_v1'
DATA = str(ROOT/'PCP-MV/data/nuscenes'); GATE = 3.0

def evaluate(arm):
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    cfg = config_factory('tracking_nips_2019'); cfg.class_names = ['pedestrian']
    TrackingEval(config=cfg, result_path=str(OUT/arm/'tracking_result.json'), eval_set='val',
                 output_dir=str(OUT/arm), verbose=True, nusc_version='v1.0-trainval', nusc_dataroot=DATA).main()
if len(sys.argv) == 3 and sys.argv[1] == 'eval':
    evaluate(sys.argv[2]); sys.exit()

base = json.load(open(CEIL/'BASE/tracking_result.json'))
frames = json.load(open(ROOT/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
scene_of, pos, ts, sid = {}, {}, {}, -1
for f in frames:
    if f['first']: sid += 1; k = 0
    scene_of[f['token']] = sid; pos[f['token']] = k; ts[f['token']] = f['timestamp']; k += 1

# ---- box table: one entry per BASE box
toks, rows_i = [], []
for t, rows in base['results'].items():
    for i in range(len(rows)): toks.append(t); rows_i.append(i)
N = len(toks)
P = np.array([base['results'][t][i]['translation'][:2] for t, i in zip(toks, rows_i)])
V = np.array([base['results'][t][i]['velocity'][:2] for t, i in zip(toks, rows_i)])
FR = np.array([pos[t] for t in toks]); TS = np.array([ts[t] for t in toks]); SC = np.array([scene_of[t] for t in toks])
TID = [str(base['results'][t][i]['tracking_id']) for t, i in zip(toks, rows_i)]

def cost(seq):
    """seq: box indices sorted by frame. Sum of constant-velocity residuals between consecutive boxes."""
    if len(seq) < 2: return 0.
    a, b = np.array(seq[:-1]), np.array(seq[1:])
    dt = (TS[b]-TS[a])[:, None]
    return float(np.linalg.norm(P[b]-P[a]-0.5*(V[a]+V[b])*dt, axis=1).sum())

def repair(scene_boxes, L, tau):
    """scene_boxes: dict track -> {frame: box}. Mutates; returns number of exchanges."""
    n_swaps = 0
    while True:
        best = None
        tr = list(scene_boxes)
        for x, z in itertools.combinations(tr, 2):
            fx, fz = scene_boxes[x], scene_boxes[z]
            lo, hi = max(min(fx), min(fz)), min(max(fx), max(fz))
            if lo > hi: continue
            close = [f for f in range(lo, hi+1) if f in fx and f in fz
                     and np.linalg.norm(P[fx[f]]-P[fz[f]]) <= GATE]
            if not close: continue
            c0 = cost([fx[f] for f in sorted(fx)]) + cost([fz[f] for f in sorted(fz)])
            ends_all = max(max(fx), max(fz))
            for s in range(max(lo, min(close)-1), min(hi, max(close)+1)+1):
                es = list(range(s, min(s+L, hi+1)))
                if L == 0: es = []
                es.append(ends_all)                     # tail exchange
                for e in sorted(set(es)):
                    nx = {f: b for f, b in fx.items() if not s <= f <= e}
                    nz = {f: b for f, b in fz.items() if not s <= f <= e}
                    for f, b in fx.items():
                        if s <= f <= e: nz[f] = b
                    for f, b in fz.items():
                        if s <= f <= e: nx[f] = b
                    if not nx or not nz: continue
                    d = cost([nx[f] for f in sorted(nx)]) + cost([nz[f] for f in sorted(nz)]) - c0
                    if d < -tau and (best is None or d < best[0]): best = (d, x, z, nx, nz)
        if best is None: return n_swaps
        _, x, z, nx, nz = best; scene_boxes[x], scene_boxes[z] = nx, nz; n_swaps += 1

def build():
    sb = defaultdict(lambda: defaultdict(dict))
    for b in range(N): sb[SC[b]][TID[b]][FR[b]] = b
    return sb

def _job(a):
    L, tau, s = a
    trs = {k: dict(v) for k, v in sb_all[s].items()}
    return repair(trs, L, tau), trs

def labels_of(sb):
    lab = np.empty(N, dtype=object)
    for s, trs in sb.items():
        for tid, fb in trs.items():
            for b in fb.values(): lab[b] = tid
    return lab

if __name__ == '__main__':
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.common.loaders import load_gt
    from nuscenes.eval.tracking.data_classes import TrackingBox
    config_factory('tracking_nips_2019')
    nusc = NuScenes(version='v1.0-trainval', dataroot=DATA, verbose=False)
    gt = load_gt(nusc, 'val', TrackingBox, verbose=False); del nusc
    owner = np.full(N, None, dtype=object); idx = defaultdict(list)
    for b in range(N): idx[toks[b]].append(b)
    for t, bs in idx.items():
        g = [x for x in gt[t] if x.tracking_name == 'pedestrian']
        if not g: continue
        G = np.array([x.translation[:2] for x in g]); D = np.linalg.norm(P[bs][:, None]-G[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(D <= 2., D, 1e6))):
            if D[i, j] <= 2.: owner[bs[i]] = g[j].tracking_id

    def switches(lab, scenes):
        tr = defaultdict(list)
        for b in range(N):
            if SC[b] in scenes and owner[b] is not None: tr[SC[b], lab[b]].append((FR[b], owner[b]))
        n = 0
        for v in tr.values():
            v.sort(); n += sum(1 for a, c in zip(v, v[1:]) if a[1] != c[1])
        pieces = defaultdict(set)
        for b in range(N):
            if SC[b] in scenes and owner[b] is not None: pieces[owner[b]].add(lab[b])
        return n, sum(len(p) for p in pieces.values()) - len(pieces)

    even = {s for s in set(SC) if s % 2 == 0}; odd = set(SC) - even
    lab0 = np.array(TID, dtype=object)
    sw0 = {h: switches(lab0, S) for h, S in (('even', even), ('odd', odd))}
    print('BASE owner switches / extra pieces', sw0, flush=True)
    grid = {}
    from multiprocessing import Pool
    cfgs = list(itertools.product((0, 4, 8), (0.25, 0.5, 1.0, 2.0)))
    sb_all = build()
    jobs = [(L, tau, s) for L, tau in cfgs for s in sb_all]
    with Pool(64) as pool:
        outs = pool.map(_job, jobs, chunksize=1)
    done = {}
    for (L, tau, s), (n, trs) in zip(jobs, outs): done.setdefault((L, tau), []).append((s, n, trs))
    for L, tau in cfgs:
        sb = {s: trs for s, _, trs in done[L, tau]}; n = sum(x for _, x, _ in done[L, tau])
        lab = labels_of(sb)
        r = {h: switches(lab, S) for h, S in (('even', even), ('odd', odd))}
        grid['L%d_tau%g' % (L, tau)] = dict(L=L, tau=tau, exchanges=n, lab=lab, **r)
        print('L %d tau %.2f exchanges %4d  even sw/pieces %s  odd sw/pieces %s' % (L, tau, n, r['even'], r['odd']), flush=True)
    # choose on EVEN scenes: fewest owner switches + extra pieces
    key = min(grid, key=lambda k: sum(grid[k]['even']))
    print('CHOSEN (even scenes)', key, flush=True)
    L0, tau0 = grid[key]['L'], grid[key]['tau']
    arms = [k for k in grid if grid[k]['L'] == L0 or (grid[k]['tau'] == tau0)][:6]
    for a in arms:
        res = {t: [dict(r) for r in rows] for t, rows in base['results'].items()}
        for b in range(N): res[toks[b]][rows_i[b]]['tracking_id'] = grid[a]['lab'][b]
        (OUT/a).mkdir(exist_ok=True)
        json.dump(dict(results=res, meta=base['meta']), open(OUT/a/'tracking_result.json', 'w'))
    procs = [subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'eval', a],
                              stdout=open(OUT/a/'eval.log', 'w'), stderr=subprocess.STDOUT) for a in arms]
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), 'evaluation failed: %s' % dict(zip(arms, codes))
    keys = ['amota', 'amotp', 'recall', 'motar', 'mota', 'ids', 'frag', 'tp', 'fp', 'fn']
    summary = dict(chosen=key, base_switches=sw0,
                   grid={k: {kk: vv for kk, vv in v.items() if kk != 'lab'} for k, v in grid.items()})
    for a in ['BASE'] + arms:
        m = json.load(open((CEIL if a == 'BASE' else OUT)/a/'metrics_summary.json'))
        summary[a] = {k: m['label_metrics'][k]['pedestrian'] for k in keys}
        print('%-14s ' % a + '  '.join('%s %.4g' % (k, summary[a][k]) for k in keys), flush=True)
    json.dump(summary, open(OUT/'summary.json', 'w'), indent=1)
    print('DONE', flush=True)
