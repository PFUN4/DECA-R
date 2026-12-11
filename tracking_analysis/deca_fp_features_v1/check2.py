import json, glob, pickle
import numpy as np
from pyquaternion import Quaternion
REL = json.load(open('/home/local/data/friday/PCP-MV/eval_results/results_nusc.json'))['results']
infos = {i['token']: i for i in pickle.load(open('/home/local/data/friday/PCP-MV/data/nuscenes/nuscenes_infos_val.pkl', 'rb'))['infos']}
CLS = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
D, S, hi = [], [], []
for f in sorted(glob.glob('val/*.npz')):
    z = np.load(f); tok = str(z['token']); inf = infos[tok]
    R1, t1 = Quaternion(inf['lidar2ego_rotation']).rotation_matrix, np.array(inf['lidar2ego_translation'])
    R2, t2 = Quaternion(inf['ego2global_rotation']).rotation_matrix, np.array(inf['ego2global_translation'])
    g = (z['boxes'][:, :3] @ R1.T + t1) @ R2.T + t2; lab = np.array([CLS[int(l)] for l in z['labels']])
    for r in REL[tok]:
        m = lab == r['detection_name']
        if not m.any(): D.append(99); continue
        d = np.linalg.norm(g[m, :2] - np.array(r['translation'][:2]), axis=1); k = d.argmin()
        D.append(d[k]); S.append(abs(z['scores'][m][k] - r['detection_score'])); hi.append(r['detection_score'] >= 0.3)
D, S, hi = np.array(D), np.array(S), np.array(hi)
print('released boxes %d; nearest same-class extracted box: median %.4f m; share < 1 cm %.4f, < 5 cm %.4f, < 20 cm %.4f' % (len(D), np.median(D), np.mean(D < .01), np.mean(D < .05), np.mean(D < .2)))
print('score >= 0.3 (%d boxes): share < 5 cm %.4f, < 20 cm %.4f; |score diff| median %.4f' % (hi.sum(), np.mean(D[:len(hi)][hi] < .05), np.mean(D[:len(hi)][hi] < .2), np.median(S[hi])))
