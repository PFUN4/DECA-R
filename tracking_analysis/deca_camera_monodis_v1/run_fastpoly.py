"""Fast-Poly on the camera-only MonoDIS val detections: deca_fastpoly_v1/run.py unchanged except the detections path and
the output folder (see run_simple.py for the detection source)."""
from pathlib import Path
SRC = Path('/home/local/data/friday/deca_fastpoly_v1/run.py').read_text()
A = "OUT = _out('deca_fastpoly_v1')"; B = "DETS = ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'"
assert SRC.count(A) == 1 and SRC.count(B) == 1
SRC = SRC.replace(A, "OUT = _out('deca_camera_monodis_v1/fastpoly')").replace(B, "DETS = Path('/home/local/data/friday/downloads/detection-mapillary/mapillary_val.json')")
exec(compile(SRC, __file__, 'exec'))
