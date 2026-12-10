"""Step 3c of the publication plan (NOTES.md section 19): do the linkers of section 17 look different under metrics
that charge for wrong associations? AMOTA barely did (section 17: the learned linker doubles join precision but
matches the hand-set rule). This scores the same tracks with HOTA (DetA, AssA), IDF1 and MOTA, per class.

Metric definitions: a port of TrackEval's HOTA, Identity and CLEAR eval_sequence/combine code (JonathonLuiten/TrackEval
commit 12c8791b, read, not executed), on nuScenes boxes:
  * GT and predicted tracks are exactly the devkit's (TrackingEval: class ranges, point filter, GT interpolation, track
    mean scores); I1 = devkit interpolation of predictions on (as in AMOTA), I0 = off (section 15 control).
  * similarity S = max(0, 1 - d/4 m), d = BEV centre distance (the devkit's center_distance). TrackEval's 0.5 threshold
    for IDF1 and MOTA is then d <= 2 m, the devkit's TP distance; HOTA averages alpha 0.05..0.95, i.e. d <= 3.8..0.2 m.
  * HOTA, IDF1 and MOTA need one score threshold. For every arm, class and interpolation setting it is chosen on TRAIN32
    by HOTA over THRS ("own"); "common" uses BASE's train choice for every arm. Val is scored once at those.
  * Paired scene bootstrap over the 150 val scenes (10,000 resamples) of the mean-of-7 differences.
Arms: the released tracker (BASE), the hand-set rule linker (HEUR) and the learned linker at TAU 0.2 (LEARN20), all from
deca_gapfill_v1; plus the learned linker at deca_gapfill_v2's selected TAU (LEARNSEL) once v2 has picked one that is not 0.2.
Usage: run.py [--root PATH] -> whole experiment;  run.py score SPLIT ARM INTERP -> per-scene records for one arm."""
import os, sys
from pathlib import Path
def _root():
    """Work folder holding PCP-MV/ and the experiment folders. --root PATH or $TRACKING_ROOT; default: two levels up."""
    if '--root' in sys.argv:
        i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
    r = Path(os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]).resolve()
    if not (r/'PCP-MV').is_dir(): sys.exit('pass --root PATH: the folder that contains PCP-MV/ (got %s)' % r)
    os.environ['TRACKING_ROOT'] = str(r); return r
def _out(name):
    p = _root()/name; p.mkdir(parents=True, exist_ok=True); return p
ROOT = _root(); OUT = _out('deca_hota_idf1_v1')
import json, subprocess, time
import numpy as np
from scipy.optimize import linear_sum_assignment
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'
V1, V2 = ROOT/'deca_gapfill_v1', ROOT/'deca_gapfill_v2'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
THRS = np.round(np.arange(0, 0.61, 0.05), 2)            # track-score thresholds
ALPHAS = np.arange(0.05, 0.99, 0.05); NA = len(ALPHAS)  # TrackEval's HOTA alphas
DSCALE, TH = 4.0, 0.5                                    # S = 1 - d/4;  IDF1/MOTA threshold 0.5 <=> d <= 2 m
B, SEED = 10000, 20261212
EPS = np.finfo('float').eps
ARMS = {'BASE': {'train': V1/'TRAIN_BASE', 'val': REL}, 'HEUR': {'train': V1/'TRAIN_HEUR', 'val': V1/'VAL_HEUR'},
        'LEARN20': {'train': V1/'TRAIN_LEARN_t0.2', 'val': V1/'VAL_LEARN'}}
if (V2/'summary.json').exists():
    _tau = json.load(open(V2/'summary.json'))['tau']
    if _tau != 0.2: ARMS['LEARNSEL'] = {'train': V2/('TRAIN_LEARN_t%g' % _tau), 'val': V2/'VAL_LEARN_SEL'}

# ------------------------------------------------------------------ TrackEval port
# record layout per (class, threshold, scene): HOTA_TP, HOTA_FN, HOTA_FP, AssA, AssRe, AssPr (NA each), then
# IDTP, IDFN, IDFP, CLR_TP, CLR_FN, CLR_FP, IDSW, Frag
NF = 6*NA + 8
def hota_seq(gt_ids, tr_ids, sims, ngi, nti):
    r = np.zeros(NF); tp, fn, fp = r[0:NA], r[NA:2*NA], r[2*NA:3*NA]
    ngd, ntd = sum(map(len, gt_ids)), sum(map(len, tr_ids))
    if ntd == 0: fn[:] = ngd; return r
    if ngd == 0: fp[:] = ntd; return r
    pm = np.zeros((ngi, nti)); gc = np.zeros((ngi, 1)); tc = np.zeros((1, nti))
    for g, t, s in zip(gt_ids, tr_ids, sims):
        den = s.sum(0)[None] + s.sum(1)[:, None] - s; iou = np.zeros_like(s); m = den > 0 + EPS
        iou[m] = s[m]/den[m]; pm[g[:, None], t[None]] += iou; gc[g] += 1; tc[0, t] += 1
    gas = pm/(gc + tc - pm)
    mc = np.zeros((NA, ngi, nti))
    for g, t, s in zip(gt_ids, tr_ids, sims):
        if len(g) == 0: fp += len(t); continue
        if len(t) == 0: fn += len(g); continue
        rows, cols = linear_sum_assignment(-(gas[g[:, None], t[None]]*s))
        sv = s[rows, cols]
        for a, al in enumerate(ALPHAS):
            ok = sv >= al - EPS; n = int(ok.sum())
            tp[a] += n; fn[a] += len(g) - n; fp[a] += len(t) - n
            if n: mc[a][g[rows[ok]], t[cols[ok]]] += 1
    for a in range(NA):
        m = mc[a]; d = np.maximum(1, tp[a])
        r[3*NA + a] = np.sum(m*(m/np.maximum(1, gc + tc - m)))/d
        r[4*NA + a] = np.sum(m*(m/np.maximum(1, gc)))/d
        r[5*NA + a] = np.sum(m*(m/np.maximum(1, tc)))/d
    return r
def identity_seq(gt_ids, tr_ids, sims, ngi, nti):
    ngd, ntd = sum(map(len, gt_ids)), sum(map(len, tr_ids))
    if ntd == 0: return 0, ngd, 0
    if ngd == 0: return 0, 0, ntd
    pm = np.zeros((ngi, nti)); gc = np.zeros(ngi); tc = np.zeros(nti)
    for g, t, s in zip(gt_ids, tr_ids, sims):
        ig, it = np.nonzero(s >= TH); pm[g[ig], t[it]] += 1; gc[g] += 1; tc[t] += 1
    n = ngi + nti; fpm = np.zeros((n, n)); fnm = np.zeros((n, n))
    fpm[ngi:, :nti] = 1e10; fnm[:ngi, nti:] = 1e10
    for i in range(ngi): fnm[i, :nti] = gc[i]; fnm[i, nti + i] = gc[i]
    for j in range(nti): fpm[:ngi, j] = tc[j]; fpm[j + ngi, j] = tc[j]
    fnm[:ngi, :nti] -= pm; fpm[:ngi, :nti] -= pm
    rows, cols = linear_sum_assignment(fnm + fpm)
    idfn = int(fnm[rows, cols].sum()); idfp = int(fpm[rows, cols].sum())
    return int(gc.sum()) - idfn, idfn, idfp
def clear_seq(gt_ids, tr_ids, sims, ngi, nti):
    ngd, ntd = sum(map(len, gt_ids)), sum(map(len, tr_ids))
    if ntd == 0: return 0, ngd, 0, 0, 0
    if ngd == 0: return 0, 0, ntd, 0, 0
    TP = FN = FP = SW = 0
    frag = np.zeros(ngi); prev = np.full(ngi, np.nan); prev_t = np.full(ngi, np.nan)
    for g, t, s in zip(gt_ids, tr_ids, sims):
        if len(g) == 0: FP += len(t); continue
        if len(t) == 0: FN += len(g); continue
        sm = 1000*(t[None, :] == prev_t[g[:, None]]) + s; sm[s < TH - EPS] = 0
        rows, cols = linear_sum_assignment(-sm); ok = sm[rows, cols] > 0 + EPS
        rows, cols = rows[ok], cols[ok]; mg, mt = g[rows], t[cols]
        pm = prev[mg]; SW += int(np.sum(~np.isnan(pm) & (mt != pm)))
        notprev = np.isnan(prev_t); prev[mg] = mt; prev_t[:] = np.nan; prev_t[mg] = mt
        frag += notprev & ~np.isnan(prev_t)
        TP += len(mg); FN += len(g) - len(mg); FP += len(t) - len(mg)
    return TP, FN, FP, SW, int(np.sum(frag[frag > 0] - 1))
def seq_record(gt_ids, tr_ids, sims):
    ngi = 1 + max([int(x.max()) for x in gt_ids if len(x)] + [-1]); nti = 1 + max([int(x.max()) for x in tr_ids if len(x)] + [-1])
    r = hota_seq(gt_ids, tr_ids, sims, ngi, nti)
    r[6*NA:6*NA + 3] = identity_seq(gt_ids, tr_ids, sims, ngi, nti)
    r[6*NA + 3:] = clear_seq(gt_ids, tr_ids, sims, ngi, nti)
    return r
def combine(R, w):
    """R: (K, NF) per-scene records; w: (K,) or (Bn, K) scene multiplicities. TrackEval's combine_sequences, weighted."""
    w = np.atleast_2d(w); tp, fn, fp = w @ R[:, :NA], w @ R[:, NA:2*NA], w @ R[:, 2*NA:3*NA]
    assa = (w @ (R[:, 3*NA:4*NA]*R[:, :NA]))/np.maximum(1., tp)
    deta = tp/np.maximum(1, tp + fn + fp)
    idtp, idfn, idfp, ctp, cfn, cfp, sw, frag = (w @ R[:, 6*NA:]).T
    return dict(HOTA=np.sqrt(deta*assa).mean(1), DetA=deta.mean(1), AssA=assa.mean(1),
                IDF1=idtp/np.maximum(1., idtp + 0.5*idfp + 0.5*idfn), MOTA=(ctp - cfp - sw)/np.maximum(1., ctp + cfn),
                IDSW=sw, Frag=frag)

# ------------------------------------------------------------------ one arm: per-scene records at every threshold
def score(split, arm, interp):
    import nuscenes.eval.tracking.evaluate as E
    import nuscenes.eval.tracking.loaders as TL
    import nuscenes.eval.common.loaders as CL
    from nuscenes.eval.common.config import config_factory
    if split == 'train':
        import nuscenes.utils.splits as S
        names = json.load(open(V1/'train32_scenes.json'))
        def splits(verbose=False):
            d = S.create_splits_scenes(); d['train'] = list(names); return d
        CL.create_splits_scenes = splits; TL.create_splits_scenes = splits
    if not interp:
        orig = TL.create_tracks
        def create_tracks(all_boxes, nusc, eval_split, gt):
            if gt: return orig(all_boxes, nusc, eval_split, gt)
            keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t
            try: return orig(all_boxes, nusc, eval_split, gt)
            finally: TL.interpolate_tracks = keep
        E.create_tracks = create_tracks
    d = OUT/split/('%s_I%d' % (arm, interp)); d.mkdir(parents=True, exist_ok=True)
    ev = E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(ARMS[arm][split]/'tracking_result.json'),
                        eval_set=split, output_dir=str(d), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
    scenes = sorted(ev.tracks_gt)
    R = np.zeros((len(CLASSES), len(THRS), len(scenes), NF))
    for ci, c in enumerate(CLASSES):
        for k, st in enumerate(scenes):
            tg, tp = ev.tracks_gt[st], ev.tracks_pred.get(st, {})
            gmap, frames = {}, []
            for ts in sorted(tg):
                g = [b for b in tg[ts] if b.tracking_name == c]; p = [b for b in tp.get(ts, []) if b.tracking_name == c]
                gi = np.array([gmap.setdefault(b.tracking_id, len(gmap)) for b in g], int)
                gx = np.array([b.translation[:2] for b in g], float).reshape(-1, 2)
                px = np.array([b.translation[:2] for b in p], float).reshape(-1, 2)
                S = np.maximum(0., 1 - np.linalg.norm(gx[:, None] - px[None], axis=2)/DSCALE)
                frames.append((gi, [b.tracking_id for b in p], np.array([b.tracking_score for b in p], float), S))
            for j, thr in enumerate(THRS):
                tmap, gts, trs, sims = {}, [], [], []
                for gi, pid, psc, S in frames:
                    keep = np.nonzero(psc >= thr)[0]
                    gts.append(gi); sims.append(S[:, keep])
                    trs.append(np.array([tmap.setdefault(pid[i], len(tmap)) for i in keep], int))
                R[ci, j, k] = seq_record(gts, trs, sims)
        print('SCORED', split, arm, interp, c, flush=True)
    np.save(d/'records.npy', R); json.dump(scenes, open(d/'scenes.json', 'w'))
if len(sys.argv) == 5 and sys.argv[1] == 'score':
    score(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()

# ------------------------------------------------------------------ sanity checks of the port on hand-made sequences
def _seq(gt, tr, dist):
    """gt, tr: per frame lists of ids; dist: per frame (n_gt, n_tr) distance arrays (m)."""
    return seq_record([np.array(x, int) for x in gt], [np.array(x, int) for x in tr],
                      [np.maximum(0, 1 - np.array(d, float).reshape(len(g), len(t))/DSCALE) for g, t, d in zip(gt, tr, dist)])
def _m(r): return {k: float(v[0]) for k, v in combine(r[None], np.ones(1)).items()}
perfect = _m(_seq([[0]]*4, [[0]]*4, [[[0]]]*4))
assert all(abs(perfect[k] - 1) < 1e-12 for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA')), perfect
split = _m(_seq([[0]]*4, [[0], [0], [1], [1]], [[[0]]]*4))       # one GT, two tracker IDs half each
assert abs(split['DetA'] - 1) < 1e-12 and abs(split['AssA'] - 0.5) < 1e-12 and abs(split['IDF1'] - 0.5) < 1e-12 \
    and split['IDSW'] == 1 and abs(split['MOTA'] - 0.75) < 1e-12, split
far = _m(_seq([[0]]*2, [[0]]*2, [[[3.0]]]*2))                     # 3 m off: no IDF1/MOTA match, HOTA alphas <= 0.25
assert far['IDF1'] == 0 and abs(far['DetA'] - 5/19) < 1e-12, far
print('PORT CHECKS passed (perfect, split track, distance threshold)', flush=True)

# ------------------------------------------------------------------ run every arm (1 at a time: memory is shared with v2)
jobs = [(s, a, i) for s in ('train', 'val') for a in ARMS for i in (1, 0)]
for s, a, i in jobs:
    d = OUT/s/('%s_I%d' % (a, i))
    if (d/'records.npy').exists(): continue
    d.mkdir(parents=True, exist_ok=True)
    rc = subprocess.call(['nice', '-n', '19', sys.executable, __file__, 'score', s, a, str(i)],
                         stdout=open(d/'score.log', 'w'), stderr=subprocess.STDOUT)
    assert rc == 0, 'scoring failed: %s %s I%d' % (s, a, i)
    print('JOB', s, a, i, 'done', flush=True)

REC = {(s, a, i): np.load(OUT/s/('%s_I%d' % (a, i))/'records.npy') for s, a, i in jobs}
for s in ('train', 'val'):
    sc = [json.load(open(OUT/s/('%s_I%d' % (a, i))/'scenes.json')) for a in ARMS for i in (1, 0)]
    assert all(x == sc[0] for x in sc), 'scene lists differ'
K = {s: REC[s, 'BASE', 1].shape[2] for s in ('train', 'val')}
METRICS = ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDSW')
def full(s, a, i, ci, j): return {k: float(v[0]) for k, v in combine(REC[s, a, i][ci, j], np.ones(K[s])).items()}
# thresholds chosen on train by HOTA
choice = {(a, i): [int(np.argmax([full('train', a, i, ci, j)['HOTA'] for j in range(len(THRS))])) for ci in range(len(CLASSES))]
          for a in ARMS for i in (1, 0)}
for i in (1, 0):
    for a in ARMS:
        print('THRESH I%d %-8s own %s  common(BASE) %s' % (i, a, [float(THRS[j]) for j in choice[a, i]],
                                                          [float(THRS[j]) for j in choice['BASE', i]]), flush=True)
def table(s, a, i, ch):
    per = {c: full(s, a, i, ci, ch[ci]) for ci, c in enumerate(CLASSES)}
    per['mean'] = {m: float(np.mean([per[c][m] for c in CLASSES])) for m in METRICS}
    return per
res = {}
for mode in ('own', 'common'):
    for s in ('train', 'val'):
        for i in (1, 0):
            for a in ARMS:
                ch = choice[a, i] if mode == 'own' else choice['BASE', i]
                t = table(s, a, i, ch); res['%s|%s|I%d|%s' % (mode, s, i, a)] = t
                print('%-6s %-5s I%d %-8s ' % (mode, s, i, a) + '  '.join('%s %.2f' % (m, 100*t['mean'][m] if m != 'IDSW' else t['mean'][m])
                                                                       for m in METRICS), flush=True)
# paired scene bootstrap on val, mean of 7 classes
rng = np.random.default_rng(SEED); Kv = K['val']
W = np.stack([np.bincount(rng.integers(0, Kv, Kv), minlength=Kv) for _ in range(B)]).astype(float)
def boot_mean(a, i, ch):
    out = {m: np.zeros(B) for m in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA')}
    for ci in range(len(CLASSES)):
        r = combine(REC['val', a, i][ci, ch[ci]], W)
        for m in out: out[m] += r[m]/len(CLASSES)
    return out
COMP = [('HEUR', 'BASE'), ('LEARN20', 'BASE'), ('LEARN20', 'HEUR')]
if 'LEARNSEL' in ARMS: COMP += [('LEARNSEL', 'BASE'), ('LEARNSEL', 'HEUR')]
boot = {}
for mode in ('own', 'common'):
    for i in (1, 0):
        D = {a: boot_mean(a, i, choice[a, i] if mode == 'own' else choice['BASE', i]) for a in ARMS}
        for a, b0 in COMP:
            key = '%s|I%d|%s - %s' % (mode, i, a, b0); boot[key] = {}
            for m in D[a]:
                d = 100*(D[a][m] - D[b0][m]); pt = 100*(res['%s|val|I%d|%s' % (mode, i, a)]['mean'][m] - res['%s|val|I%d|%s' % (mode, i, b0)]['mean'][m])
                boot[key][m] = dict(delta=pt, ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                    p_le_0=float(np.mean(d <= 0)), p_ge_0=float(np.mean(d >= 0)))
            print('BOOT %-30s ' % key + '  '.join('%s %+.2f [%+.2f,%+.2f]' % (m, v['delta'], *v['ci95']) for m, v in boot[key].items()), flush=True)
json.dump(dict(arms=list(ARMS), thresholds=THRS.tolist(), alphas=ALPHAS.tolist(), dscale_m=DSCALE, match_threshold=TH,
               choice={'%s|I%d' % k: [float(THRS[j]) for j in v] for k, v in choice.items()}, results=res, bootstrap=boot,
               B=B, seed=SEED, trackeval_commit='12c8791b303e0a0b50f753af204249e622d0281a'),
          open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
