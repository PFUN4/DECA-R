"""CPU check of the feature pass: (1) boxes match the released PCP-MV val detections (eval_results/results_nusc.json)
after LiDAR -> global transform; (2) features are non-trivial at boxes."""
import json, glob, pickle, sys
import numpy as np
from pyquaternion import Quaternion
REL = json.load(open('/home/local/data/friday/PCP-MV/eval_results/results_nusc.json'))['results']
infos = {i['token']: i for i in pickle.load(open('/home/local/data/friday/PCP-MV/data/nuscenes/nuscenes_infos_val.pkl', 'rb'))['infos']}
CLS = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
d_all, n_ex, n_rel, fl_norm, sc_diff, cls_ok = [], 0, 0, [], [], []
files = sorted(glob.glob('val/*.npz'))[:int(sys.argv[1]) if len(sys.argv) > 1 else None]
for f in files:
    z = np.load(f); tok = str(z['token']); inf = infos[tok]
    R1, t1 = Quaternion(inf['lidar2ego_rotation']).rotation_matrix, np.array(inf['lidar2ego_translation'])
    R2, t2 = Quaternion(inf['ego2global_rotation']).rotation_matrix, np.array(inf['ego2global_translation'])
    g = (z['boxes'][:, :3] @ R1.T + t1) @ R2.T + t2
    rel = REL[tok]; P = np.array([r['translation'] for r in rel]); n_ex += len(g); n_rel += len(rel)
    if len(P) and len(g):
        D = np.linalg.norm(g[:, None, :2] - P[None, :, :2], axis=2); j = D.argmin(1); d = D.min(1)
        d_all += list(d)
        for a, b in zip(range(len(g)), j):
            if d[a] < 0.05:
                sc_diff.append(abs(float(z['scores'][a]) - rel[b]['detection_score'])); cls_ok.append(CLS[int(z['labels'][a])] == rel[b]['detection_name'])
    fl_norm.append(float(np.linalg.norm(z['feat_lidar'].astype(np.float32), axis=1).mean()) if len(g) else 0)
d_all = np.array(d_all)
print('samples %d  boxes extracted %d  released %d' % (len(files), n_ex, n_rel))
print('nearest released box: median %.4f m, 99%% %.4f m, share < 5 cm %.4f' % (np.median(d_all), np.percentile(d_all, 99), np.mean(d_all < 0.05)))
print('matched: |score diff| max %.4f, class agreement %.4f' % (max(sc_diff), np.mean(cls_ok)))
print('mean feature norm at boxes (lidar) %.2f' % np.mean(fl_norm))
