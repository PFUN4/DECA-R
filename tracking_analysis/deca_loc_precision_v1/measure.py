"""E5a. How precisely does each detector localise objects? PRE-REGISTERED (committed before its first run, 19 Dec 2026;
DECA-R/report/preregistration_tits_2026-12-19.md). Descriptive; no test.
Ground truth: the devkit's own val GT for detection (load_gt, add_center_dist, filter_eval_boxes with detection_cvpr_2019
class ranges), restricted to the 7 tracking classes. Detections: each detector's val result file, restricted to the 7
classes and to the released tracker's input filter (deca_second_detector_v1.score_filter: what the trackers consume).
Matching per sample and class as the devkit's detection matching: detections by descending score, each to the nearest
unmatched GT centre within 2 m. For each match, the centre error e (xy, metres) is split into a radial component (along
the line from the ego vehicle to the GT centre; ego = LIDAR_TOP key-frame ego pose) and a tangential one.
Reported per detector and class: n matches, median and mean |e|, |e_radial|, |e_tangential|, and the share of matches with
|e| > 1 m. Also writes ego_xy.json (sample token -> ego x, y) for the noise experiment (run_noise.py).
Usage: python -I measure.py"""
import json, sys
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); OUT = Path(__file__).resolve().parent; DATA = str(F/'PCP-MV/data/nuscenes')
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
DETS = {'PCP-MV': F/'PCP-MV/eval_results/results_nusc.json',
        'CenterPoint': F/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json',
        'MonoDIS': F/'downloads/detection-mapillary/mapillary_val.json',
        'StreamPETR': F/'deca_streampetr_v1/out/results_nusc_val.json'}
_sd = (F/'deca_second_detector_v1/run.py').read_text()
exec(_sd[_sd.index('def score_filter(rows):'):_sd.index('class ', _sd.index('def score_filter(rows):'))])
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import load_gt, add_center_dist, filter_eval_boxes
from nuscenes.eval.detection.data_classes import DetectionBox
nusc = NuScenes('v1.0-trainval', DATA, verbose=False); cfg = config_factory('detection_cvpr_2019')
gt = load_gt(nusc, 'val', DetectionBox, verbose=False); gt = add_center_dist(nusc, gt); gt = filter_eval_boxes(nusc, gt, cfg.class_range)
ego = {}
for tok in gt.sample_tokens:
    sd = nusc.get('sample_data', nusc.get('sample', tok)['data']['LIDAR_TOP']); ego[tok] = nusc.get('ego_pose', sd['ego_pose_token'])['translation'][:2]
json.dump(ego, open(OUT/'ego_xy.json', 'w'))
res = {}
for det, path in DETS.items():
    R_ = json.load(open(path))['results']; E = {c: [] for c in CLASSES}
    for tok in gt.sample_tokens:
        rows = score_filter([r for r in R_.get(tok, []) if r['detection_name'] in CLASSES])
        ex = np.array(ego[tok])
        for c in CLASSES:
            G = np.array([b.translation[:2] for b in gt[tok] if b.detection_name == c], float).reshape(-1, 2)
            P = sorted([r for r in rows if r['detection_name'] == c], key=lambda r: -r['detection_score'])
            used = np.zeros(len(G), bool)
            for r in P:
                if not len(G): break
                d = np.linalg.norm(G - np.array(r['translation'][:2]), axis=1); d[used] = np.inf; k = int(np.argmin(d))
                if d[k] > 2.0: continue
                used[k] = True; e = np.array(r['translation'][:2]) - G[k]; u = G[k] - ex; u = u/max(np.linalg.norm(u), 1e-9)
                er = float(e @ u); E[c].append((float(np.linalg.norm(e)), abs(er), float(abs(u[0]*e[1] - u[1]*e[0]))))
    def summ(v):
        a = np.array(v).reshape(-1, 3)
        return dict(n=len(a), median_abs=float(np.median(a[:, 0])) if len(a) else None, mean_abs=float(a[:, 0].mean()) if len(a) else None,
                    median_radial=float(np.median(a[:, 1])) if len(a) else None, median_tangential=float(np.median(a[:, 2])) if len(a) else None,
                    mean_radial=float(a[:, 1].mean()) if len(a) else None, mean_tangential=float(a[:, 2].mean()) if len(a) else None,
                    share_over_1m=float(np.mean(a[:, 0] > 1)) if len(a) else None)
    res[det] = dict(by_class={c: summ(E[c]) for c in CLASSES}, pooled=summ(sum(E.values(), [])))
    p = res[det]['pooled']
    print('%-11s n %6d | |e| med %.3f mean %.3f | radial med %.3f | tangential med %.3f | >1 m %.3f' % (
        det, p['n'], p['median_abs'], p['mean_abs'], p['median_radial'], p['median_tangential'], p['share_over_1m']), flush=True)
json.dump(res, open(OUT/'summary_measure.json', 'w'), indent=1)
print('DONE', flush=True)
