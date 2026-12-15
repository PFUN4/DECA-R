"""Poly-MOT, SimpleTrack, MCTrack on the camera-only StreamPETR val detections: deca_published_trackers_v1/run.py unchanged
except the detections path, the output folder and the converted-input folder (see run_simple.py for the source).
Usage: run_published.py PM|ST|MC (and the driver's eval/extract sub-commands)."""
from pathlib import Path
SRC = Path('/home/local/data/friday/deca_published_trackers_v1/run.py').read_text()
R = [("OUT = _out('deca_published_trackers_v1')", "OUT = _out('deca_camera_streampetr_v1/published')"),
     ("DETS = ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'", "DETS = Path('/home/local/data/friday/deca_streampetr_v1/out/results_nusc_val.json')"),
     ("IN = ROOT/'deca_fastpoly_v1/fastpoly_inputs'", "IN = OUT/'inputs'; IN.mkdir(exist_ok=True)")]
for a, b in R:
    assert SRC.count(a) == 1, a; SRC = SRC.replace(a, b)
exec(compile(SRC, __file__, 'exec'))
