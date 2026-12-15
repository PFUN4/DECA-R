"""Reproduction check for StreamPETR val detections before any tracking: official nuScenes detection evaluation
(devkit 1.1.11, detection_cvpr_2019) of out/results_nusc_val.json. Published (README model zoo, this config):
NDS 57.1, mAP 48.2. Gate: |NDS - 57.1| <= 0.5 and |mAP - 48.2| <= 0.5, else stop and diagnose (no tracking).
Run with the pcp-mv env on CPU:  python -I eval_det.py"""
import json, sys
from nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.evaluate import DetectionEval
W = '/home/local/data/friday/deca_streampetr_v1'; RES = W + '/out/results_nusc_val.json'
r = json.load(open(RES)); assert len(r['results']) == 6019, len(r['results'])
nusc = NuScenes(version='v1.0-trainval', dataroot='/home/local/data/friday/PCP-MV/data/nuscenes', verbose=False)
ev = DetectionEval(nusc, config=config_factory('detection_cvpr_2019'), result_path=RES, eval_set='val',
                   output_dir=W + '/det_eval', verbose=True)
m = ev.main(render_curves=False)
nds, mAP = 100*m['nd_score'], 100*m['mean_ap']
ok = abs(nds - 57.1) <= 0.5 and abs(mAP - 48.2) <= 0.5
out = dict(NDS=round(nds, 2), mAP=round(mAP, 2), published=dict(NDS=57.1, mAP=48.2), reproduced=ok,
           per_class_AP={k: round(100*v, 2) for k, v in m['mean_dist_aps'].items()})
json.dump(out, open(W + '/det_eval/reproduction.json', 'w'), indent=1)
print('REPRODUCTION', 'PASS' if ok else 'FAIL', out, flush=True)
sys.exit(0 if ok else 1)
