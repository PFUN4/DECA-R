"""GPU feature pass for track-level false-positive suppression (truck/trailer; NOTES.md, GPU item 2).
Runs the released PCP-MV detector (BEVFusion, configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/
convfuser.yaml, checkpoints/pcp_mv_baseline_plus_dw_re.pth) in eval mode, unchanged, and for every output box samples
two BEV feature maps at the box centre (bilinear):
  * lidar:  the LiDAR encoder output before fusion (256 ch, 180 x 180, 0.6 m cells from -54 m);
  * neck:   the decoder neck output the detection head reads (512 ch, 180 x 180).
Per sample it writes <out>/<split>/<token>.npz: boxes (N x 9, LiDAR frame: x y z dx dy dz yaw vx vy), scores, labels,
feat_lidar (N x 256, fp16), feat_neck (N x 512, fp16). For val it also samples both maps at the released PCP-MV detections
(eval_results/results_nusc.json, the tracker's input), in their file order: rel_feat_lidar, rel_feat_neck; the
re-run's own boxes differ slightly from the released ones (fp16/spconv nondeterminism), so the released positions are
the ones the tracking experiment uses. Finished samples are skipped on restart (resumable).
Peak VRAM (torch.cuda.max_memory_allocated) and timing are written to <out>/logs/memory.jsonl in a finally block.
No training, no gradients, no change to the model.
Usage: extract.py --split val|train [--max-samples N] [--tokens-file JSON list of sample tokens] [--out DIR] [--tag NAME]"""
import argparse, json, os, sys, time
from pathlib import Path

REPO = Path('/home/local/data/friday/PCP-MV')
CONFIG = 'configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml'
CKPT = '/home/local/data/friday/checkpoints/pcp_mv_baseline_plus_dw_re.pth'
PC_MIN, CELL, GRID = -54.0, 0.6, 180


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'train'], required=True)
    ap.add_argument('--max-samples', type=int, default=0)
    ap.add_argument('--tokens-file', default='')
    ap.add_argument('--out', default='/home/local/data/friday/deca_fp_features_v1')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--rel-json', default=str(REPO/'eval_results/results_nusc.json'))
    a = ap.parse_args()
    out = Path(a.out); (out/a.split).mkdir(parents=True, exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    os.chdir(REPO); sys.path.insert(0, str(REPO))

    import numpy as np
    import torch
    import torch.nn.functional as F
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from torchpack.utils.config import configs
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.utils import recursive_eval

    t_start = time.time(); n_done = n_skip = 0; per_sample = []; orient = []
    rec = dict(tag=a.split + ':' + a.tag, device=None)
    try:
        configs.load(CONFIG, recursive=True)
        cfg = Config(recursive_eval(configs), filename=CONFIG)
        cfg.model.pretrained = None; cfg.model.train_cfg = None
        dcfg = cfg.data.test
        dcfg.test_mode = True
        if a.split == 'train': dcfg.ann_file = dcfg.dataset_root + 'nuscenes_infos_train.pkl'
        dataset = build_dataset(dcfg)
        infos = dataset.data_infos
        idx = list(range(len(infos)))
        if a.tokens_file:
            keep = set(json.load(open(a.tokens_file)))
            idx = [i for i in idx if infos[i]['token'] in keep]
        if a.max_samples: idx = idx[:a.max_samples]
        n_skip = sum((out/a.split/(infos[i]['token'] + '.npz')).exists() for i in idx)
        idx = [i for i in idx if not (out/a.split/(infos[i]['token'] + '.npz')).exists()]
        REL = json.load(open(a.rel_json))['results'] if a.split == 'val' else None
        from functools import partial
        from pyquaternion import Quaternion
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, idx), batch_size=1, shuffle=False,
                                             num_workers=a.workers, collate_fn=partial(collate, samples_per_gpu=1))
        model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
        if cfg.get('fp16', None) is not None: wrap_fp16_model(model)
        load_checkpoint(model, CKPT, map_location='cpu')
        model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
        rec['device'] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        cap = {}
        m = model.module
        h1 = m.encoders['lidar']['backbone'].register_forward_hook(lambda mod, i, o: cap.__setitem__('lidar', o))
        h2 = m.decoder['neck'].register_forward_hook(lambda mod, i, o: cap.__setitem__('neck', o[0] if isinstance(o, (list, tuple)) else o))

        def sample(fmap, xy):
            """fmap: (C, A, B) with A indexed by x and B by y (checked below); xy: (N, 2) LiDAR metres -> (N, C)."""
            g = (xy - PC_MIN)/CELL/GRID*2 - 1                       # [-1, 1] over the map
            grid = torch.stack([g[:, 1], g[:, 0]], 1)[None, :, None]  # grid_sample: (x->W=B=y, y->H=A=x)
            return F.grid_sample(fmap[None].float(), grid, align_corners=False)[0, :, :, 0].T

        with torch.no_grad():
            t0 = time.time()
            for k, (i, data) in enumerate(zip(idx, loader)):
                tok = infos[i]['token']; dst = out/a.split/(tok + '.npz')
                res = model(return_loss=False, rescale=True, **data)[0]
                b = res['boxes_3d']; xyz = b.gravity_center; xy = xyz[:, :2].cuda()
                L, N = cap['lidar'][0], cap['neck'][0]
                assert L.shape[-2:] == (GRID, GRID) and N.shape[-2:] == (GRID, GRID), (L.shape, N.shape)
                fl, fn = sample(L, xy), sample(N, xy)
                if len(xy) and k < 50:                               # orientation check: norm at boxes, as indexed vs transposed
                    flt = sample(L.transpose(-1, -2), xy)
                    orient.append((float(fl.norm(dim=1).mean()), float(flt.norm(dim=1).mean())))
                t = b.tensor.numpy()
                boxes = np.concatenate([xyz.numpy(), t[:, 3:7], t[:, 7:9] if t.shape[1] >= 9 else np.zeros((len(t), 2))], 1)
                extra = {}
                if REL is not None:                                  # released boxes: global -> ego -> LiDAR frame
                    inf = infos[i]; P = np.array([r['translation'] for r in REL[tok]], float).reshape(-1, 3)
                    P = (P - np.array(inf['ego2global_translation'])) @ Quaternion(inf['ego2global_rotation']).rotation_matrix
                    P = (P - np.array(inf['lidar2ego_translation'])) @ Quaternion(inf['lidar2ego_rotation']).rotation_matrix
                    pxy = torch.tensor(P[:, :2], dtype=torch.float32).cuda()
                    extra = dict(rel_xy_lidar=P[:, :2].astype(np.float32),
                                 rel_feat_lidar=sample(L, pxy).cpu().numpy().astype(np.float16),
                                 rel_feat_neck=sample(N, pxy).cpu().numpy().astype(np.float16))
                tmp = dst.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, token=tok, boxes=boxes.astype(np.float32), scores=res['scores_3d'].numpy(),
                                    labels=res['labels_3d'].numpy(), feat_lidar=fl.cpu().numpy().astype(np.float16),
                                    feat_neck=fn.cpu().numpy().astype(np.float16), **extra)
                os.replace(tmp, dst)
                n_done += 1; per_sample.append(time.time() - t0); t0 = time.time()
                if n_done % 25 == 0:
                    print('done %d / %d (skipped %d)  %.2f s/sample  peak %.2f GB' % (
                        n_done, len(idx), n_skip, np.mean(per_sample[-25:]), torch.cuda.max_memory_allocated()/1e9), flush=True)
        h1.remove(); h2.remove()
        rec['status'] = 'PASS'
    except BaseException as e:
        rec['status'] = 'FAIL: %s: %s' % (type(e).__name__, e); raise
    finally:
        import numpy as np, torch
        rec.update(samples_done=n_done, samples_skipped=n_skip, wall_s=round(time.time() - t_start, 1),
                   s_per_sample_median=float(np.median(per_sample)) if per_sample else None,
                   orientation_norm_indexed_vs_transposed=[float(np.mean([o[0] for o in orient])), float(np.mean([o[1] for o in orient]))] if orient else None)
        if torch.cuda.is_available():
            rec.update(peak_allocated_gb=round(torch.cuda.max_memory_allocated()/1e9, 3),
                       peak_reserved_gb=round(torch.cuda.max_memory_reserved()/1e9, 3))
        with open(Path(a.out)/'logs'/'memory.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
        print('MEMORY', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
