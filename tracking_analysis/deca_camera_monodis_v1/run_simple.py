"""Camera-only detector for the interpolation-off check (closes 'two detectors, both with LiDAR').
Detections: the official nuScenes camera-only baseline (Mapillary/MonoDIS, Simonelli et al. 2019), mapillary_val.json
from https://www.nuscenes.org/data/detection-mapillary.zip (listed in the nuscenes-devkit tracking README; meta:
use_camera only). Data only, no third-party code run. MonoDIS predicts no velocity: every velocity is 0.
This file runs deca_second_detector_v1/run.py UNCHANGED except for two strings (detections path, output folder):
arms PUB, PUB_RULE, KF, KF_PRED, KF_RULE, each with devkit prediction interpolation on (I1) and off (I0), paired scene
bootstrap. Tracker settings are those used for LiDAR detections; nothing is tuned."""
from pathlib import Path
SRC = Path('/home/local/data/friday/deca_second_detector_v1/run.py').read_text()
A = "OUT = _out('deca_second_detector_v1')"; B = "DETS = ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'"
assert SRC.count(A) == 1 and SRC.count(B) == 1
SRC = SRC.replace(A, "OUT = _out('deca_camera_monodis_v1')").replace(B, "DETS = Path('/home/local/data/friday/downloads/detection-mapillary/mapillary_val.json')")
exec(compile(SRC, __file__, 'exec'))
