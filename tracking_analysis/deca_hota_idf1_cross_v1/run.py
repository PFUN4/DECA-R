"""Does the rule linker's identity gain (NOTES.md section 19: AssA, IDF1, HOTA on the released PCP-MV tracker)
transfer to other trackers and detectors? Scores the linker pairs of parts A, B and Fast-Poly (sections 22-24) with the
same TrackEval port as deca_hota_idf1_v1 (HOTA, DetA, AssA, IDF1, MOTA), on val, interpolation on (I1) and off (I0):
  * PUB vs PUB_RULE, CenterPoint detections (deca_second_detector_v1)
  * KF vs KF_RULE, CenterPoint detections (deca_second_detector_v1)
  * FP vs FP_RULE, Fast-Poly on CenterPoint detections (deca_fastpoly_v1)
  * KF vs KF_RULE, PCP-MV detections (deca_second_tracker_v1)
These trackers have no TRAIN32 outputs, so the per-class score thresholds cannot be chosen on train as in
deca_hota_idf1_v1. Headline: both arms of a pair use the BASE thresholds deca_hota_idf1_v1 chose on TRAIN32 (fixed in
advance, nothing chosen on val). Robustness: the difference at every threshold in THRS (same threshold for all classes).
Paired scene bootstrap, 10,000 resamples, of the mean-of-7 differences.
Usage: run.py [--root PATH] -> whole experiment;  run.py score val ARM INTERP -> per-scene records for one arm."""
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
ROOT = _root(); OUT = _out('deca_hota_idf1_cross_v1')
import json, subprocess, time
import numpy as np
from scipy.optimize import linear_sum_assignment
DATA = str(ROOT/'PCP-MV/data/nuscenes')
V1 = ROOT/'deca_gapfill_v1'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
THRS = np.round(np.arange(0, 0.61, 0.05), 2)
ALPHAS = np.arange(0.05, 0.99, 0.05); NA = len(ALPHAS)
DSCALE, TH = 4.0, 0.5
B, SEED = 10000, 20261216
EPS = np.finfo('float').eps
SD, FPD, ST = ROOT/'deca_second_detector_v1', ROOT/'deca_fastpoly_v1', ROOT/'deca_second_tracker_v1'
ARMS = {'CP_PUB': {'val': SD/'PUB'}, 'CP_PUB_RULE': {'val': SD/'PUB_RULE'}, 'CP_KF': {'val': SD/'KF'},
        'CP_KF_RULE': {'val': SD/'KF_RULE'}, 'CP_FP': {'val': FPD/'FP'}, 'CP_FP_RULE': {'val': FPD/'FP_RULE'},
        'PM_KF': {'val': ST/'KF'}, 'PM_KF_RULE': {'val': ST/'KF_RULE'}}
PAIRS = [('CP_PUB_RULE', 'CP_PUB'), ('CP_KF_RULE', 'CP_KF'), ('CP_FP_RULE', 'CP_FP'), ('PM_KF_RULE', 'PM_KF')]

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

# ------------------------------------------------------------------ run every arm, 2 at a time (50 GB memory limit)
jobs = [(a, i) for a in ARMS for i in (1, 0)]
running = []
def _wait(n):
    while len(running) > n:
        for p, a, i in list(running):
            if p.poll() is not None:
                assert p.returncode == 0, 'scoring failed: %s I%d' % (a, i); running.remove((p, a, i)); print('JOB', a, i, 'done', flush=True)
        time.sleep(5)
for a, i in jobs:
    d = OUT/'val'/('%s_I%d' % (a, i))
    if (d/'records.npy').exists(): continue
    d.mkdir(parents=True, exist_ok=True); _wait(1)
    running.append((subprocess.Popen(['nice', '-n', '19', sys.executable, __file__, 'score', 'val', a, str(i)],
                                     stdout=open(d/'score.log', 'w'), stderr=subprocess.STDOUT), a, i))
_wait(0)

REC = {(a, i): np.load(OUT/'val'/('%s_I%d' % (a, i))/'records.npy') for a, i in jobs}
sc = [json.load(open(OUT/'val'/('%s_I%d' % (a, i))/'scenes.json')) for a, i in jobs]
assert all(x == sc[0] for x in sc), 'scene lists differ'
K = REC[jobs[0]].shape[2]
METRICS = ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA')
ref = json.load(open(ROOT/'deca_hota_idf1_v1'/'summary.json'))['choice']
FIXED = {i: [int(np.argmin(np.abs(THRS - t))) for t in ref['BASE|I%d' % i]] for i in (1, 0)}
for i in (1, 0): print('FIXED thresholds I%d (deca_hota_idf1_v1 BASE, TRAIN32):' % i, [float(THRS[j]) for j in FIXED[i]], flush=True)
def mean7(a, i, ch, w):
    out = None
    for ci in range(len(CLASSES)):
        r = combine(REC[a, i][ci, ch[ci]], w)
        out = {m: r[m]/len(CLASSES) for m in METRICS} if out is None else {m: out[m] + r[m]/len(CLASSES) for m in METRICS}
    return out
ONE = np.ones(K)
rng = np.random.default_rng(SEED); W = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(B)]).astype(float)
res, boot, sweep = {}, {}, {}
for i in (1, 0):
    for a in ARMS:
        t = mean7(a, i, FIXED[i], ONE); res['I%d|%s' % (i, a)] = {m: 100*float(v[0]) for m, v in t.items()}
        print('VAL I%d %-12s ' % (i, a) + '  '.join('%s %.2f' % (m, res['I%d|%s' % (i, a)][m]) for m in METRICS), flush=True)
    for a, b0 in PAIRS:
        Da, Db = mean7(a, i, FIXED[i], W), mean7(b0, i, FIXED[i], W)
        key = 'I%d|%s - %s' % (i, a, b0); boot[key] = {}
        for m in METRICS:
            d = 100*(Da[m] - Db[m])
            boot[key][m] = dict(delta=res['I%d|%s' % (i, a)][m] - res['I%d|%s' % (i, b0)][m],
                                ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le_0=float(np.mean(d <= 0)))
        print('BOOT %-30s ' % key + '  '.join('%s %+.2f [%+.2f,%+.2f]' % (m, v['delta'], *v['ci95']) for m, v in boot[key].items()), flush=True)
        sweep[key] = {}
        for j, thr in enumerate(THRS):
            ch = [j]*len(CLASSES); xa, xb = mean7(a, i, ch, ONE), mean7(b0, i, ch, ONE)
            sweep[key]['%.2f' % thr] = {m: 100*float(xa[m][0] - xb[m][0]) for m in METRICS}
        print('SWEEP %-30s AssA ' % key + ' '.join('%+.2f' % sweep[key][k]['AssA'] for k in sweep[key]) +
              ' | IDF1 ' + ' '.join('%+.2f' % sweep[key][k]['IDF1'] for k in sweep[key]), flush=True)
json.dump(dict(arms={a: str(v['val']) for a, v in ARMS.items()}, pairs=PAIRS, thresholds=THRS.tolist(),
               fixed_thresholds={'I%d' % i: [float(THRS[j]) for j in FIXED[i]] for i in (1, 0)}, results=res, bootstrap=boot,
               sweep=sweep, B=B, seed=SEED, trackeval_commit='12c8791b303e0a0b50f753af204249e622d0281a'),
          open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
