"""Cross-check of our TrackEval port (deca_hota_idf1_v1, NOTES.md section 19) against TrackEval itself
(github.com/JonathonLuiten/TrackEval, commit 12c8791b, its HOTA, Identity and CLEAR metric classes, unmodified).
The same real val sequences (devkit tracks, BEV similarity S = max(0, 1 - d/4 m), per-class score thresholds) go to both;
per-scene and combined HOTA, DetA, AssA, IDF1, MOTA, IDSW are compared. Arms: released tracker (BASE) and the rule
linker (HEUR) on PCP-MV val, interpolation on (I1) and off (I0), all 7 classes, at section 19's BASE TRAIN32 thresholds.
Usage: run.py [--root PATH]"""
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
ROOT = _root(); OUT = _out('deca_trackeval_check_v1')
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(ROOT/'third_party/TrackEval'))
from trackeval.metrics import HOTA as TE_HOTA, Identity as TE_ID, CLEAR as TE_CLEAR
DATA = str(ROOT/'PCP-MV/data/nuscenes'); REL = ROOT/'PCP-MV/tools/nusc_tracking/res'; V1 = ROOT/'deca_gapfill_v1'
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
ALPHAS = np.arange(0.05, 0.99, 0.05); NA = len(ALPHAS)
DSCALE, TH = 4.0, 0.5
EPS = np.finfo('float').eps
ARMS = {'BASE': REL, 'HEUR': V1/'VAL_HEUR'}
THR = json.load(open(ROOT/'deca_hota_idf1_v1'/'summary.json'))['choice']

# ------------------------------------------------------------------ our port (copied verbatim)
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


# ------------------------------------------------------------------ both on the same sequences
import nuscenes.eval.tracking.evaluate as E
import nuscenes.eval.tracking.loaders as TL
from nuscenes.eval.common.config import config_factory
te = [TE_HOTA(), TE_ID(), TE_CLEAR()]
orig = TL.create_tracks
out, worst = {}, {}
for arm, path in ARMS.items():
    for interp in (1, 0):
        def create_tracks(all_boxes, nusc, eval_split, gt, _i=interp):
            if gt or _i: return orig(all_boxes, nusc, eval_split, gt)
            keep = TL.interpolate_tracks; TL.interpolate_tracks = lambda t: t
            try: return orig(all_boxes, nusc, eval_split, gt)
            finally: TL.interpolate_tracks = keep
        E.create_tracks = create_tracks
        ev = E.TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(path/'tracking_result.json'),
                            eval_set='val', output_dir=str(OUT/('%s_I%d' % (arm, interp))), verbose=False,
                            nusc_version='v1.0-trainval', nusc_dataroot=DATA)
        thr = THR['BASE|I%d' % interp]
        for ci, c in enumerate(CLASSES):
            ours, theirs = [], {'HOTA': {}, 'Identity': {}, 'CLEAR': {}}
            for st in sorted(ev.tracks_gt):
                tg, tp = ev.tracks_gt[st], ev.tracks_pred.get(st, {})
                gmap, tmap, gts, trs, sims = {}, {}, [], [], []
                for ts in sorted(tg):
                    g = [b for b in tg[ts] if b.tracking_name == c]
                    p = [b for b in tp.get(ts, []) if b.tracking_name == c and b.tracking_score >= thr[ci]]
                    gi = np.array([gmap.setdefault(b.tracking_id, len(gmap)) for b in g], int)
                    ti = np.array([tmap.setdefault(b.tracking_id, len(tmap)) for b in p], int)
                    gx = np.array([b.translation[:2] for b in g], float).reshape(-1, 2)
                    px = np.array([b.translation[:2] for b in p], float).reshape(-1, 2)
                    gts.append(gi); trs.append(ti); sims.append(np.maximum(0., 1 - np.linalg.norm(gx[:, None] - px[None], axis=2)/DSCALE))
                ours.append(seq_record(gts, trs, sims))
                data = dict(num_timesteps=len(gts), num_gt_ids=len(gmap), num_tracker_ids=len(tmap),
                            num_gt_dets=int(sum(map(len, gts))), num_tracker_dets=int(sum(map(len, trs))),
                            gt_ids=gts, tracker_ids=trs, similarity_scores=sims)
                for m in te: theirs[m.get_name()][st] = m.eval_sequence(data)
            R = np.array(ours); mine = {k: float(v[0]) for k, v in combine(R, np.ones(len(R))).items()}
            T = {m.get_name(): m.combine_sequences(theirs[m.get_name()]) for m in te}
            ref = dict(HOTA=float(np.mean(T['HOTA']['HOTA'])), DetA=float(np.mean(T['HOTA']['DetA'])),
                       AssA=float(np.mean(T['HOTA']['AssA'])), IDF1=float(T['Identity']['IDF1']),
                       MOTA=float(T['CLEAR']['MOTA']), IDSW=float(T['CLEAR']['IDSW']))
            diff = {k: abs(mine[k] - ref[k]) for k in ref}
            key = '%s_I%d|%s' % (arm, interp, c); out[key] = dict(ours={k: mine[k] for k in ref}, trackeval=ref, absdiff=diff)
            print('%-22s ' % key + '  '.join('%s %.4f/%.4f' % (k, mine[k], ref[k]) for k in ref) + '  max|diff| %.1e' % max(diff.values()), flush=True)
        del ev
mx = {k: max(v['absdiff'][k] for v in out.values()) for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDSW')}
print('MAX ABS DIFF over %d arm/class cases: ' % len(out) + '  '.join('%s %.2e' % kv for kv in mx.items()), flush=True)
json.dump(dict(trackeval_commit='12c8791b303e0a0b50f753af204249e622d0281a', cases=out, max_abs_diff=mx), open(OUT/'summary.json', 'w'), indent=1)
print('DONE', flush=True)
