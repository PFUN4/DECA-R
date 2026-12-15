"""CPU dry run before any GPU job: build StreamPETR's test dataset from the first measurement chunk exactly as tools/test.py
does (plugin import, config, cfg-options ann_file override) and load the first two samples through the test pipeline.
Catches path, config and pipeline errors without a GPU. Run from the workspace folder."""
import os, sys, importlib
os.chdir('/home/local/data/friday/deca_streampetr_v1'); sys.path.insert(0, os.getcwd())
import mmcv
from mmcv import Config
CFG = 'projects/configs/StreamPETR/stream_petr_vov_flash_800_bs2_seq_24e.py'
cfg = Config.fromfile(CFG)
importlib.import_module('projects.mmdet3d_plugin')
data = mmcv.load('data/nuscenes/nuscenes2d_temporal_infos_val.pkl')
first_scene = data['infos'][0]['scene_token']
infos = [i for i in data['infos'] if i['scene_token'] == first_scene]
os.makedirs('chunks', exist_ok=True); mmcv.dump(dict(infos=infos, metadata=data['metadata']), 'chunks/dry.pkl')
cfg.merge_from_dict({'data.test.ann_file': 'chunks/dry.pkl'}); cfg.data.test.test_mode = True
from mmdet3d.datasets import build_dataset
ds = build_dataset(cfg.data.test)
print('dataset', type(ds).__name__, 'len', len(ds), 'scene frames', len(infos))
for k in range(2):
    s = ds[k]
    img = s['img'][0].data if isinstance(s['img'], list) else s['img'].data
    meta = s['img_metas'][0].data if isinstance(s['img_metas'], list) else s['img_metas'].data
    print('sample', k, 'img', tuple(img.shape), 'scene_token' in meta or 'scene_token' in str(list(meta)[:40]), 'prev_exists' in s or 'prev_exists' in meta)
print('DRY RUN OK')
