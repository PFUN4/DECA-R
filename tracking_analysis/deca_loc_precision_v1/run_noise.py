"""E5b. Does camera-like localisation error alone turn the gap-filling bonus into a penalty? PRE-REGISTERED (committed before
its first run, 19 Dec 2026; DECA-R/report/preregistration_tits_2026-12-19.md).
Intervention: CenterPoint's val detections with every detection centre moved along the line of sight from the ego vehicle
(ego_xy.json from measure.py) by e ~ N(0, SIGMA^2) metres, independently per detection (seed 20261219 + round(100 SIGMA)).
Nothing else changes (size, rotation, velocity, score, class). SIGMA in {0.25, 0.5, 1.0, 2.0}; SIGMA = 0 is the existing
deca_second_detector_v1 run. The tracking and evaluation are deca_second_detector_v1/run.py UNCHANGED except four strings:
detections path, output folder, ARMS (PUB, KF: the released greedy tracker and the Kalman tracker) and COMP.
Usage: NOISE_SIGMA=0.5 python -I run_noise.py   (the runner re-invokes this file for eval/extract jobs; SIGMA via env)"""
import json, sys, os
from pathlib import Path
import numpy as np
F = Path('/home/local/data/friday'); HERE = Path(__file__).resolve().parent
SIGMA = float(os.environ['NOISE_SIGMA']); assert SIGMA in (0.25, 0.5, 1.0, 2.0)
tag = 's%03d' % round(100*SIGMA); DP = HERE/'dets'/('centerpoint_radial_%s.json' % tag)
if not DP.exists():
    src = json.load(open(F/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json')); ego = json.load(open(HERE/'ego_xy.json'))
    rng = np.random.default_rng(20261219 + round(100*SIGMA)); n = 0
    for tok in sorted(src['results']):
        ex = np.array(ego[tok])
        for r in src['results'][tok]:
            p = np.array(r['translation'][:2], float); u = p - ex; u = u/max(np.linalg.norm(u), 1e-9)
            q = p + rng.normal(0., SIGMA)*u; r['translation'] = [float(q[0]), float(q[1])] + list(r['translation'][2:]); n += 1
    DP.parent.mkdir(exist_ok=True); json.dump(src, open(DP, 'w')); print('noisy detections written', n, DP, flush=True)
SRC = (F/'deca_second_detector_v1/run.py').read_text()
REP = [("OUT = _out('deca_second_detector_v1')", "OUT = _out('deca_loc_precision_v1/%s')" % tag),
       ("DETS = ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'", "DETS = Path(%r)" % str(DP)),
       ("ARMS = ('PUB', 'PUB_RULE', 'KF', 'KF_PRED', 'KF_RULE')", "ARMS = ('PUB', 'KF')"),
       ("""COMP = [('PUB_I1', 'PUB_I0'), ('PUB_RULE_I1', 'PUB_I1'), ('PUB_RULE_I0', 'PUB_I0'), ('KF_I1', 'PUB_I1'), ('KF_I1', 'KF_I0'),
        ('KF_RULE_I1', 'KF_I1'), ('KF_RULE_I0', 'KF_I0'), ('KF_PRED_I1', 'KF_I1'), ('KF_PRED_I1', 'KF_PRED_I0')]""",
        "COMP = [('PUB_I1', 'PUB_I0'), ('KF_I1', 'KF_I0'), ('KF_I1', 'PUB_I1')]"),
       # scheduling only (19 Dec 18:59, after pre-registration): sub-jobs one at a time so the run fits the memory gate
       ("run_jobs(jobs, par=2)", "run_jobs(jobs, par=int(os.environ.get('NOISE_PAR', '1')))")]
for a, b in REP:
    assert SRC.count(a) == 1, a; SRC = SRC.replace(a, b)
exec(compile(SRC, str(HERE/'run_noise.py'), 'exec'))
