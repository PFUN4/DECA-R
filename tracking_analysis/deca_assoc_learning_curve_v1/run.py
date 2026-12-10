"""CPU learning-curve check: does a learned identity cue from frozen PCP-MV LiDAR BEV features
improve with more training scenes, at the pedestrian decisions the tracker actually finds contested?

Features : 256-d LiDAR pre-fusion BEV feature, bilinearly sampled at each detection centre (lidar frame;
           map indexed [x, y], 0.6 m cells from -54 m; verified empirically). Camera features not used (v1).
Labels   : nuScenes GT pedestrian instance matched within 2 m (Hungarian per sample) -- same for TRAIN and DEV.
Decisions: detection d at frame t whose GT person was also detected at t-1. Candidates = all pedestrian
           detections at t-1 within R of d's back-projected centre (ct - v*dt), as the tracker gates.
           'Contested' = >=2 candidates including the true predecessor. R = 1 m (tracker gate) and 2 m.
Cue      : MLP 256->128->64, L2-normalised, InfoNCE over the same candidate sets on TRAIN (3 m pool).
Curve    : k = 4, 8, 16, 32 TRAIN scenes, 5 random subsets/seeds each; k = 0 is raw-feature cosine.
Metric   : DEV49 top-1 accuracy at contested decisions: geometry only, cue only, and geometry+cue
           (logistic over [distance, cosine] fitted on the same TRAIN subset)."""
import glob, json, sys, os, time
from collections import defaultdict
from pathlib import Path
from multiprocessing import Pool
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
ROOT = _root(); OUT = _out('deca_assoc_learning_curve_v1')
sys.path.insert(0, str(ROOT/'deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources'))
PED = {'human.pedestrian.adult','human.pedestrian.child','human.pedestrian.construction_worker','human.pedestrian.police_officer'}

def bev_feature(L, x, y):
    u, v = (x+54.)/0.6 - .5, (y+54.)/0.6 - .5
    i0, j0 = int(np.floor(u)), int(np.floor(v)); a, b = u-i0, v-j0
    f = np.zeros(L.shape[0], np.float32)
    for di, dj, w in ((0,0,(1-a)*(1-b)), (1,0,a*(1-b)), (0,1,(1-a)*b), (1,1,a*b)):
        i, j = min(max(i0+di,0),179), min(max(j0+dj,0),179)
        f += w*L[:, i, j]
    return f

def frame_features(job):
    token, maps, heads, idxs = job
    L = np.load(maps)['lidar_prefusion'][0]; gc = np.load(heads)['gravity_center']
    return token, np.stack([bev_feature(L, *gc[k][:2]) for k in idxs]) if idxs else np.zeros((0,256),np.float32)

def load_sets():
    import trainio
    scenes = trainio.load_inputs(ROOT)                      # canonical TRAIN32 frames and rows
    loc = {}
    for nf in glob.glob(str(ROOT/'deca_primary_train_scene_gpu_cache_*/contexts/*/native_frame.json')):
        d = os.path.dirname(nf)
        if os.path.exists(d+'/raw_prefusion_maps.npz'):
            loc.setdefault(json.load(open(nf))['sample_token'], (d+'/raw_prefusion_maps.npz', d+'/returned_head_arrays.npz'))
    for ix in glob.glob(str(ROOT/'deca_primary_train_scene_gpu_cache_*/frame_source_index.json')):
        for e in json.load(open(ix))['frames']:
            loc.setdefault(e['sample_token'], (e['files']['raw_maps']['path'], e['files']['returned_head_arrays']['path']))
    train = []
    for s in scenes:
        fr = [dict(token=f['token'], ts=f['timestamp'], rows=[r for r in f['rows'] if r['detection_name']=='pedestrian'],
                   files=loc[f['token']]) for f in s['frames']]
        train.append(dict(name=s['name'], group=' / '.join(s['group']), frames=fr))
    idx = json.load(open(ROOT/'deca_development_gpu_cache_0000_0048_v1/frame_source_index.json'))['frames']
    by = defaultdict(list)
    for e in idx: by[e['scene_name']].append(e)
    dev = []
    for name, es in sorted(by.items()):
        es.sort(key=lambda e: e['scene_frame_index']); fr = []
        for e in es:
            rows = [json.loads(l) for l in open(e['files']['accepted_detection_payload']['path'])]
            rows = [r for r in rows if r['detection_name']=='pedestrian']
            fr.append(dict(token=e['sample_token'], ts=rows[0]['sample_timestamp_us'] if rows else None, rows=rows,
                           files=(e['files']['raw_maps']['path'], e['files']['returned_head_arrays']['path'])))
        dev.append(dict(name=name, frames=fr))
    return train, dev

def attach(sets, nusc):
    from scipy.optimize import linear_sum_assignment
    jobs = [(f['token'], f['files'][0], f['files'][1], [r['source_detection_index'] for r in f['rows']])
            for S in sets for s in S for f in s['frames']]
    with Pool(12) as p: feats = dict(p.map(frame_features, jobs, chunksize=8))
    for S in sets:
        for s in S:
            for f in s['frames']:
                samp = nusc.get('sample', f['token']); f['ts'] = samp['timestamp']
                gts = [a for a in (nusc.get('sample_annotation', t) for t in samp['anns']) if a['category_name'] in PED]
                f['feat'] = feats[f['token']]; f['gt'] = [None]*len(f['rows'])
                if f['rows'] and gts:
                    P = np.array([r['translation'][:2] for r in f['rows']]); G = np.array([g['translation'][:2] for g in gts])
                    D = np.linalg.norm(P[:,None]-G[None], axis=2)
                    for i, j in zip(*linear_sum_assignment(np.where(D<=2., D, 1e6))):
                        if D[i,j] <= 2.: f['gt'][i] = gts[j]['instance_token']

def decisions(scene, R):
    out = []
    F = scene['frames']
    for a, b in zip(F[:-1], F[1:]):
        if not a['rows'] or not b['rows']: continue
        dt = (b['ts']-a['ts'])/1e6
        prev = np.array([r['translation'][:2] for r in a['rows']])
        for i, r in enumerate(b['rows']):
            g = b['gt'][i]
            if g is None or g not in a['gt']: continue
            q = np.array(r['translation'][:2]) - np.array(r['velocity'][:2])*dt
            dist = np.linalg.norm(prev-q, axis=1); cand = np.flatnonzero(dist <= R)
            true = a['gt'].index(g)
            if true not in cand: continue
            out.append(dict(x=b['feat'][i], C=a['feat'][cand], d=dist[cand], y=int(np.flatnonzero(cand==true)[0]),
                            contested=len(cand) >= 2))
    return out

def fit(train_dec, seed, epochs=40):
    import torch; torch.manual_seed(seed); torch.set_num_threads(16)
    data = [d for d in train_dec if len(d['C']) >= 2]
    M = max(len(d['C']) for d in data)
    X = torch.from_numpy(np.stack([d['x'] for d in data]))
    C = torch.zeros(len(data), M, 256); mask = torch.zeros(len(data), M, dtype=torch.bool)
    for n, d in enumerate(data):
        C[n, :len(d['C'])] = torch.from_numpy(d['C']); mask[n, :len(d['C'])] = True
    Y = torch.tensor([d['y'] for d in data])
    net = torch.nn.Sequential(torch.nn.Linear(256,128), torch.nn.ReLU(), torch.nn.Linear(128,64))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        for bidx in torch.randperm(len(data), generator=g).split(256):
            zx = torch.nn.functional.normalize(net(X[bidx]), dim=-1)
            zc = torch.nn.functional.normalize(net(C[bidx]), dim=-1)
            logit = torch.einsum('bd,bmd->bm', zx, zc) / 0.1
            logit = logit.masked_fill(~mask[bidx], -1e4)
            loss = torch.nn.functional.cross_entropy(logit, Y[bidx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return lambda x: torch.nn.functional.normalize(net(torch.from_numpy(x)), dim=-1).detach().numpy()

def raw(x): return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)

def cos_all(decs, emb):
    return [emb(d['C']) @ emb(d['x'][None])[0] for d in decs]

def combo_weight(train_dec, emb):
    from sklearn.linear_model import LogisticRegression
    X, Y = [], []
    for d, c in zip(train_dec, cos_all(train_dec, emb)):
        if len(d['C']) < 2: continue
        for j in range(len(d['C'])):
            X.append([d['d'][j], c[j]]); Y.append(int(j == d['y']))
    m = LogisticRegression().fit(np.array(X), np.array(Y)); return m.coef_[0]

def evaluate(decs, emb, w):
    res = {}
    for name, sel in (('contested', [d for d in decs if d['contested']]),):
        cs = cos_all(sel, emb)
        geo = np.mean([np.argmin(d['d']) == d['y'] for d in sel])
        cue = np.mean([np.argmax(c) == d['y'] for d, c in zip(sel, cs)])
        both = np.mean([np.argmax(w[0]*d['d'] + w[1]*c) == d['y'] for d, c in zip(sel, cs)])
        res[name] = dict(n=len(sel), geometry=float(geo), cue=float(cue), geometry_plus_cue=float(both))
    return res

if __name__ == '__main__':
    t0 = time.time()
    train, dev = load_sets()
    from nuscenes import NuScenes
    nusc = NuScenes(version='v1.0-trainval', dataroot=str(ROOT/'PCP-MV/data/nuscenes'), verbose=False)
    attach((train, dev), nusc); del nusc
    print('features + labels ready %.0fs | TRAIN %d scenes %d frames | DEV %d scenes %d frames' % (time.time()-t0,
          len(train), sum(len(s['frames']) for s in train), len(dev), sum(len(s['frames']) for s in dev)), flush=True)
    results = {}
    for R in (1., 2.):
        tr = {s['name']: decisions(s, R) for s in train}
        trpool = {s['name']: decisions(s, 3.) for s in train}       # training pool includes 3 m negatives
        dv = [d for s in dev for d in decisions(s, R)]
        print('R=%.0f m | DEV decisions %d, contested %d | TRAIN contested %d' % (R, len(dv),
              sum(d['contested'] for d in dv), sum(d['contested'] for v in tr.values() for d in v)), flush=True)
        rows = []
        all_tr = [d for v in tr.values() for d in v]
        w = combo_weight(all_tr, raw)
        rows.append(dict(k=0, seed=None, **evaluate(dv, raw, w)['contested']))
        print('  k= 0 raw cosine           ', rows[-1], flush=True)
        names = sorted(tr)
        for k in (4, 8, 16, 32):
            for seed in range(5):
                rng = np.random.default_rng(1000*k+seed)
                sub = list(rng.choice(names, k, replace=False)) if k < len(names) else names
                emb = fit([d for n in sub for d in trpool[n]], seed)
                w = combo_weight([d for n in sub for d in tr[n]], emb)
                rows.append(dict(k=k, seed=seed, train_contested=sum(d['contested'] for n in sub for d in tr[n]),
                                 **evaluate(dv, emb, w)['contested']))
                print('  k=%2d seed %d' % (k, seed), {a: (round(b,4) if isinstance(b,float) else b) for a,b in rows[-1].items()}, flush=True)
        results['R%dm' % R] = rows
        for k in (0, 4, 8, 16, 32):
            rr = [r for r in rows if r['k']==k]
            print('  SUMMARY R=%.0fm k=%2d | geometry %.3f | cue %.3f ± %.3f | geometry+cue %.3f ± %.3f' % (R, k,
                  rr[0]['geometry'], np.mean([r['cue'] for r in rr]), np.std([r['cue'] for r in rr]),
                  np.mean([r['geometry_plus_cue'] for r in rr]), np.std([r['geometry_plus_cue'] for r in rr])), flush=True)
    json.dump(results, open(OUT/'results.json','w'), indent=1)
    print('DONE %.0fs' % (time.time()-t0))
