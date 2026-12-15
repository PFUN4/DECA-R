"""Runs StreamPETR's own tools/test.py unchanged and records peak GPU memory (DGX rule 4): torch.cuda.max_memory_allocated()
in a finally block, so it is written even after a crash. Usage (from the workspace folder, never from PCP-MV/):
  python -m torch.distributed.launch --nproc_per_node=1 run_test.py TAG MEMLOG <tools/test.py arguments>"""
import sys, os, json, time, runpy
rank_args = [a for a in sys.argv[1:] if a.startswith('--local_rank')]   # torch 1.9's launcher inserts --local_rank=N first
rest = [a for a in sys.argv[1:] if not a.startswith('--local_rank')]
tag, memlog = rest[0], rest[1]
sys.argv = ['tools/test.py'] + rest[2:] + rank_args
sys.path.insert(0, os.getcwd())                  # projects/ (StreamPETR plugin) is imported relative to the workspace
t0 = time.time()
try:
    runpy.run_path('tools/test.py', run_name='__main__')
finally:
    import torch
    rec = dict(tag=tag, peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else None,
               peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9 if torch.cuda.is_available() else None,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, seconds=round(time.time() - t0, 1),
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(memlog, 'a') as f: f.write(json.dumps(rec) + '\n')
    print('MEMORY', rec, flush=True)
