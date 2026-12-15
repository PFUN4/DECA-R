"""StreamPETR val inference, resumable per chunk of whole scenes (DGX rule 8). StreamPETR's streaming memory resets at the
first frame of each scene, so chunks of whole scenes give exactly the same detections as one pass.
  infer.py measure   two one-scene chunks, run as two invocations (the second must skip the first: resume test)
  infer.py val       all 150 val scenes in chunks of 10, then merge to out/results_nusc_val.json
Finished chunks (out/<chunk>.json) are skipped. Model: the released stream_petr_vov_flash_800_bs2_seq_24e, loaded from
the weights-only re-saved copy (check_checkpoint.py). Nothing is trained or tuned."""
import sys, os, json, glob, shutil, subprocess, collections
import mmcv
W = '/home/local/data/friday/deca_streampetr_v1'; os.chdir(W)
CFG = 'projects/configs/StreamPETR/stream_petr_vov_flash_800_bs2_seq_24e.py'; CKPT = W + '/stream_petr_vov_clean.pth'
VAL = 'data/nuscenes/nuscenes2d_temporal_infos_val.pkl'
os.makedirs('chunks', exist_ok=True); os.makedirs('out', exist_ok=True); os.makedirs('logs', exist_ok=True)
data = mmcv.load(VAL)                            # generated locally by prep_infos.py
infos = data['infos']; scenes = list(dict.fromkeys(i['scene_token'] for i in infos))
assert len(infos) == 6019 and len(scenes) == 150, (len(infos), len(scenes))
by = collections.defaultdict(list)
for i in infos: by[i['scene_token']].append(i)
for s in scenes: assert [x['timestamp'] for x in by[s]] == sorted(x['timestamp'] for x in by[s]), 'frames out of order'
def chunk(name, sc):
    p = 'chunks/%s.pkl' % name
    if not os.path.exists(p): mmcv.dump(dict(infos=[x for s in sc for x in by[s]], metadata=data['metadata']), p)
    return p
mode = sys.argv[1]
if mode == 'measure': plan = [('m0', scenes[:1]), ('m1', scenes[1:2])]
elif mode == 'val': plan = [('c%02d' % k, scenes[10*k:10*k + 10]) for k in range(15)]
else: sys.exit('usage: infer.py measure|val')
for name, sc in plan:
    if os.path.exists('out/%s.json' % name): print('SKIP', name, '(done)', flush=True); continue
    shutil.rmtree('test', ignore_errors=True)
    cmd = [sys.executable, '-m', 'torch.distributed.launch', '--nproc_per_node=1', '--master_port=29511', 'run_test.py', name,
           'logs/memory.jsonl', CFG, CKPT, '--launcher', 'pytorch', '--format-only', '--cfg-options', 'data.test.ann_file=' + chunk(name, sc)]
    print('RUN', name, len(sc), 'scenes', sum(len(by[s]) for s in sc), 'frames', flush=True)
    subprocess.run(cmd, check=True)
    res = glob.glob('test/**/results_nusc.json', recursive=True); assert len(res) == 1, res
    r = json.load(open(res[0])); want = {x['token'] for s in sc for x in by[s]}
    assert set(r['results']) == want, 'chunk %s: result tokens != chunk tokens' % name
    shutil.move(res[0], 'out/%s.json.tmp' % name); os.replace('out/%s.json.tmp' % name, 'out/%s.json' % name)
    print('DONE', name, sum(map(len, r['results'].values())), 'boxes', flush=True)
if mode == 'val':
    R, meta = {}, None
    for name, _ in plan:
        r = json.load(open('out/%s.json' % name)); R.update(r['results']); meta = r['meta']
    assert len(R) == 6019
    json.dump(dict(results=R, meta=meta), open('out/results_nusc_val.json', 'w'))
    print('MERGED out/results_nusc_val.json', sum(map(len, R.values())), 'boxes', flush=True)
print('ALL DONE', mode, flush=True)
