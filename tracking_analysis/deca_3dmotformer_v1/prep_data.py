"""CPU data preparation for 3DMOTFormer (deca_3dmotformer_v1).
Runs the authors' generate_data.py functions unchanged (commit 9e88c24, with SimpleTrack NMS as in their README) on
CenterPoint's published train and val detections. The test split is skipped (no test metadata or detections here).
Output: data/training/<scene>/<frame>.pkl and data/validation/... Resumable per split (a finished split is skipped).
Usage: envs/motformer/bin/python prep_data.py [--root PATH]"""
import os, sys
from pathlib import Path
if '--root' in sys.argv:
    i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
ROOT = Path(os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]).resolve()
REPO = ROOT/'third_party/3DMOTFormer'
sys.path[:0] = [str(REPO), str(REPO/'SimpleTrack')]
os.chdir(REPO)
import generate_data as G
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

OUT = ROOT/'deca_3dmotformer_v1/data'
DETS = {'training': ROOT/'centerpoint_val/infos_train_10sweeps_withvelo_filter_True.json',
        'validation': ROOT/'centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json'}
SPLIT = {'training': 'train', 'validation': 'val'}

nusc = NuScenes(version='v1.0-trainval', dataroot=str(ROOT/'PCP-MV/data/nuscenes'), verbose=True)
by_name = {s['name']: s for s in nusc.scene}
splits = create_splits_scenes()
for out_name in ('validation', 'training'):          # val first: smaller, checks the pipeline early
    done = OUT/(out_name + '.done')
    if done.exists():
        print('skip', out_name, '(done)', flush=True); continue
    det_boxes, _ = G.load_prediction(str(DETS[out_name]), 10000, G.DetectionBox, verbose=True)
    data = G.generate_nusc_seq_data(nusc, det_boxes, splits[SPLIT[out_name]], by_name, apply_nms=True)
    del det_boxes
    G.write_data(data, OUT/out_name)
    n = sum(len(s) for s in data); del data
    done.write_text('%d frames\n' % n); print(out_name, 'frames', n, flush=True)
print('DONE', flush=True)
