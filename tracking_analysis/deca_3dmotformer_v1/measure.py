"""Run the authors' train.py unchanged and always record peak GPU memory (DGX rule 4), even after a crash.
Usage: measure.py LOG_JSON -- <train.py arguments>"""
import json, os, runpy, sys, time
from pathlib import Path
log = Path(sys.argv[1]).resolve(); args = sys.argv[sys.argv.index('--') + 1:]
REPO = Path(__file__).resolve().parents[1]/'third_party/3DMOTFormer'
sys.path[:0] = [str(REPO)]; os.chdir(REPO); sys.argv = ['train.py'] + args
import torch
t0, status = time.time(), 'FAIL'
try:
    runpy.run_path('train.py', run_name='__main__'); status = 'PASS'
finally:
    rec = dict(status=status, args=args, seconds=round(time.time() - t0, 1), cuda=torch.cuda.is_available())
    if torch.cuda.is_available():
        rec.update(device=torch.cuda.get_device_name(0),
                   peak_allocated_gb=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 2**30)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f: f.write(json.dumps(rec) + '\n')
    print('MEMORY', json.dumps(rec), flush=True)
