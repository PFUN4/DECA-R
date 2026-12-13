"""Debug: run the authors' val inference on the first val scenes with a saved checkpoint and log matching stats."""
import os, sys, json, torch, numpy as np
REPO = '/home/local/data/friday/third_party/3DMOTFormer'; sys.path[:0] = [REPO]; os.chdir(REPO)
import dataset as module_dataset, model.model as module_arch
import utils.match_util as MU, eval.tracker as TR
cfg = json.load(open('/home/local/data/friday/deca_3dmotformer_v1/config_full.json'))
ck = torch.load(sys.argv[1], map_location='cpu'); NSEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 1
vd = getattr(module_dataset, cfg['val_dataset']['type'])(**cfg['val_dataset']['args'], graph_truncation_dist=cfg['graph_truncation_dist'])
m = getattr(module_arch, cfg['arch']['type'])(**cfg['arch']['args'], num_classes=vd.num_classes); m.load_state_dict(ck['state_dict']); m.eval()
orig = MU.dets_tracks_matching; stats = []
def spy(aff, mask, nd, nt, active_thresh=0.1, hungarian=True):
    r = orig(aff, mask, nd, nt, active_thresh=active_thresh, hungarian=hungarian)
    a = aff[mask]; stats.append((nt, nd, int(mask.sum()), float(a.max()) if a.numel() else -1, float((a > active_thresh).float().mean()) if a.numel() else 0, len(r[0])))
    return r
TR.dets_tracks_matching = spy
from trainer.trainer import Trainer
class T: pass
t = T(); t.device = 'cpu'; t.model = m
t.tracker = TR.Tracker(max_age=cfg['trainer']['max_age'], active_track_thresh=cfg['trainer']['active_track_thresh'], hungarian=False, graph_truncation_dist=cfg['graph_truncation_dist'])
import model.loss as module_loss; t.criterion = getattr(module_loss, cfg['loss']['type'])(**cfg['loss']['args'])
class VM:
    def update(self, *a, **k): pass
t.valid_metrics = VM()
with torch.no_grad():
    for i in range(NSEQ):
        annos = Trainer._valid_seq(t, vd[i])
for s in stats[:6]: print('tracks %d dets %d edges %d max_aff %.3f frac>thr %.3f matches %d' % s)
print('total matches', sum(s[5] for s in stats), 'frames', len(stats))
