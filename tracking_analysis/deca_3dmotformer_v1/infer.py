"""Val inference with a saved checkpoint, written exactly as the authors' Trainer._valid_epoch writes it
(their _valid_seq, unchanged). Used instead of in-training validation, whose devkit evaluation ran out of memory.
Usage: envs/motformer/bin/python infer.py CHECKPOINT OUT_JSON"""
import os, sys, json, torch
from pathlib import Path
ck_path, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
REPO = Path(__file__).resolve().parents[1]/'third_party/3DMOTFormer'; sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import dataset as module_dataset, model.model as module_arch, model.loss as module_loss
from eval.tracker import Tracker
from trainer.trainer import Trainer
torch.manual_seed(123)
ck = torch.load(ck_path, map_location='cpu'); cfg = ck['config'].config if hasattr(ck['config'], 'config') else ck['config']
vd = getattr(module_dataset, cfg['val_dataset']['type'])(**cfg['val_dataset']['args'], graph_truncation_dist=cfg['graph_truncation_dist'])
m = getattr(module_arch, cfg['arch']['type'])(**cfg['arch']['args'], num_classes=vd.num_classes); m.load_state_dict(ck['state_dict']); m.eval()
class T: pass
class VM:
    def update(self, *a, **k): pass
t = T(); t.device = 'cpu'; t.model = m; t.valid_metrics = VM()
t.criterion = getattr(module_loss, cfg['loss']['type'])(**cfg['loss']['args'])
tr = cfg['trainer']
t.tracker = Tracker(max_age=tr['max_age'], active_track_thresh=tr['active_track_thresh'], feature_update_weight=tr['feature_update_weight'],
                    hungarian=tr['hungarian_matching'], graph_truncation_dist=cfg['graph_truncation_dist'])
res = {}
with torch.no_grad():
    for i in range(len(vd)):
        res.update(Trainer._valid_seq(t, vd[i])); print('seq', i + 1, flush=True)
meta = dict(use_camera=False, use_lidar=True, use_radar=False, use_map=False, use_external=False)
out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix('.tmp')
json.dump(dict(results=res, meta=meta), open(tmp, 'w')); tmp.rename(out)
print('WROTE', out, len(res), sum(map(len, res.values())), flush=True)
