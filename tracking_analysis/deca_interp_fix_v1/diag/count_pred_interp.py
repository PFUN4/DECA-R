"""Diagnostic for the failed sanity check: count devkit interpolation calls on 3DMOTFormer predictions, by class and gap length."""
import sys, json
from collections import Counter
from pathlib import Path
OUT = Path('/home/local/data/friday/deca_interp_fix_v1')
exec(open(OUT/'run.py').read().split("if len(sys.argv) == 3 and sys.argv[1] == 'eval':")[0])
import nuscenes.eval.tracking.loaders as TL, nuscenes.eval.tracking.evaluate as E
from nuscenes.eval.common.config import config_factory
name = sys.argv[1]; orig_ib = TL.interpolate_tracking_boxes; S = {'gt': None}; C = Counter(); IDS = Counter()
def ib(l, r, rr):
    if S['gt'] is False:
        C[(r.tracking_name, l.tracking_name == r.tracking_name, round(rr, 3))] += 1; IDS[r.tracking_id] += 1
    return orig_ib(l, r, rr)
orig_ct = TL.create_tracks
def ct(all_boxes, nusc, eval_split, gt):
    S['gt'] = bool(gt)
    try: return orig_ct(all_boxes, nusc, eval_split, gt)
    finally: S['gt'] = None
TL.interpolate_tracking_boxes = ib; E.create_tracks = ct
class Stop(Exception): pass
orig_init = E.TrackingEval.__init__
ev = E.TrackingEval.__new__(E.TrackingEval)
try:
    orig_init(ev, config=config_factory('tracking_nips_2019'), result_path=str(SUB[name][0]), eval_set='val',
              output_dir=str(OUT/'diag'/name), verbose=False, nusc_version='v1.0-trainval', nusc_dataroot=DATA)
except Exception as e: print('init raised', type(e).__name__, e)
print('pred interpolation calls:', sum(C.values()), 'distinct ids:', len(IDS))
for k, v in sorted(C.items(), key=lambda kv: -kv[1])[:25]: print(k, v)
