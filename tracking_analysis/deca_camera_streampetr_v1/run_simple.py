"""Camera-only detector for the interpolation-off check (closes 'two detectors, both with LiDAR').
Detections: StreamPETR (ICCV 2023), the released stream_petr_vov_flash_800_bs2_seq_24e checkpoint run by us on nuScenes val
(deca_streampetr_v1; reproduces the published NDS 57.1 / mAP 48.2 as 57.13 / 48.18). Camera only; predicts velocity.
This file runs deca_second_detector_v1/run.py UNCHANGED except for two strings (detections path, output folder):
arms PUB, PUB_RULE, KF, KF_PRED, KF_RULE, each with devkit prediction interpolation on (I1) and off (I0), paired scene
bootstrap. Tracker settings are those used for LiDAR detections; nothing is tuned."""
from pathlib import Path
SRC = Path('/home/local/data/friday/deca_second_detector_v1/run.py').read_text()
A = "OUT = _out('deca_second_detector_v1')"; B = "DETS = ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'"
assert SRC.count(A) == 1 and SRC.count(B) == 1
SRC = SRC.replace(A, "OUT = _out('deca_camera_streampetr_v1')").replace(B, "DETS = Path('/home/local/data/friday/deca_streampetr_v1/out/results_nusc_val.json')")
exec(compile(SRC, __file__, 'exec'))
