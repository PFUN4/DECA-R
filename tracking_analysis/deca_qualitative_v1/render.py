"""Qualitative figure (paper Fig. 1): one val pedestrian, Kalman tracker on PCP-MV detections (deca_second_tracker_v1).
(a) BEV, global frame: ground truth, tracker boxes (KF), boxes the evaluator interpolates into the gap (devkit v1.1.11
formula, as run), and KF_PRED's own boxes after the track's last detection. (b) The camera image at a gap frame with
the same boxes projected. Everything drawn is read from the dataset and the saved submissions."""
import json, sys, pickle, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from pyquaternion import Quaternion
from PIL import Image
R = Path('/home/local/data/friday'); D = R/'PCP-MV/data/nuscenes'; V = D/'v1.0-trainval'; OUT = Path(__file__).resolve().parent
SC, TID = int(sys.argv[1]), sys.argv[2]
LO, HI = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10**6)
frames = json.load(open(R/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
toks, scene, si = [], [], -1
for f in frames:
    si += 1 if f['first'] else 0; toks.append(f['token']); scene.append(si)
idx = [i for i in range(len(toks)) if scene[i] == SC]
idx = idx[LO:HI + 1]
info = {x['token']: x for x in pickle.load(open(D/'nuscenes_infos_val.pkl', 'rb'))['infos']}
def trk(p):
    res = json.load(open(p))['results']; return {i: r for i in idx for r in res[toks[i]] if r['tracking_name'] == 'pedestrian' and r['tracking_id'] == TID}
KF = trk(R/'deca_second_tracker_v1/KF/tracking_result.json'); KP = trk(R/'deca_second_tracker_v1/KF_PRED/tracking_result.json')
fr = sorted(KF); last = fr[-1]; term = sorted(t for t in KP if t > last) if HI >= 10**6 else []
gaps = [(a, b) for a, b in zip(fr, fr[1:]) if b - a > 1]
FILL = {}                                                     # devkit v1.1.11 loaders.interpolate_tracks, as run
for a, b in gaps:
    for t in range(a + 1, b):
        rr = (b - t)/(b - a); L, Rb = KF[a], KF[b]
        FILL[t] = dict(translation=list((1 - rr)*np.array(L['translation']) + rr*np.array(Rb['translation'])),
                       size=L['size'], rotation=list(Quaternion.slerp(Quaternion(L['rotation']), Quaternion(Rb['rotation']), rr).elements))
cat = {c['token']: c['name'] for c in json.load(open(V/'category.json'))}
inst = {i['token']: cat[i['category_token']] for i in json.load(open(V/'instance.json'))}
want = {toks[i] for i in idx}
ann = [a for a in json.load(open(V/'sample_annotation.json')) if a['sample_token'] in want and inst[a['instance_token']].startswith('human.pedestrian')]
pos = {toks[i]: i for i in idx}
G = {}
for a in ann: G.setdefault(a['instance_token'], {})[pos[a['sample_token']]] = a
def dist(r, g): return float(np.hypot(*(np.array(r['translation'][:2]) - np.array(g['translation'][:2]))))
own = min(G, key=lambda k: np.mean([dist(KF[t], G[k][t]) if t in G[k] else 9 for t in fr]))   # the tracked person
gt = G[own]
rep = dict(scene=SC, id=TID, frames=[fr[0] - idx[0], last - idx[0]], gaps=[[a - idx[0], b - idx[0]] for a, b in gaps],
           fill_err={t - idx[0]: round(dist(FILL[t], gt[t]), 2) if t in gt else None for t in FILL},
           fill_any={t - idx[0]: round(min(dist(FILL[t], g[t]) for g in G.values() if t in g), 2) for t in FILL},
           term_any={t - idx[0]: round(min([dist(KP[t], g[t]) for g in G.values() if t in g], default=99), 2) for t in term},
           gt_frames=[min(gt) - idx[0], max(gt) - idx[0]], kf_err=round(float(np.median([dist(KF[t], gt[t]) for t in fr if t in gt])), 2))
allkf = json.load(open(R/'deca_second_tracker_v1/KF/tracking_result.json'))['results']
rep['any_kf_box_within_2m'] = {t - idx[0] + LO: [r['tracking_id'] for r in allkf[toks[t]] if r['tracking_name'] == 'pedestrian' and t in gt and dist(r, gt[t]) <= 2] for t in FILL}
print(json.dumps(rep)); json.dump(rep, open(OUT/'example.json', 'w'), indent=1)
def corners(b):                                              # BEV footprint, global frame
    w, l = b['size'][0], b['size'][1]; yaw = Quaternion(b['rotation']).yaw_pitch_roll[0]
    c = np.array([[l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]]); Rm = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return c @ Rm.T + np.array(b['translation'][:2])
mid = min(t for t in FILL if not rep['any_kf_box_within_2m'][t - idx[0] + LO])   # a gap frame where no tracker box covers the person
x = info[toks[mid]]
pts = np.fromfile(str(D/x['lidar_path'].replace('./data/nuscenes/', '')), dtype=np.float32).reshape(-1, 5)[:, :3]
pts = pts @ Quaternion(x['lidar2ego_rotation']).rotation_matrix.T + x['lidar2ego_translation']
pts = pts @ Quaternion(x['ego2global_rotation']).rotation_matrix.T + x['ego2global_translation']
pts = pts[(pts[:, 2] > 0.2 + x['ego2global_translation'][2] - 1.8) ]
C_ = dict(gt='#666666', kf='#257DE0', fill='#F47230', term='#C0392B')
allp = np.array([b['translation'][:2] for b in list(KF.values()) + list(KP.values())] + [g['translation'][:2] for g in gt.values()])
cx, cy = allp.mean(0); half = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]))/2 + 3
fig = plt.figure(figsize=(3.5, 2.05)); plt.rcParams.update({'font.size': 6.5, 'font.family': 'serif'})
ax = fig.add_axes([0.0, 0.0, 0.43, 1.0])
m = (abs(pts[:, 0] - cx) < half) & (abs(pts[:, 1] - cy) < half)
ax.scatter(pts[m, 0], pts[m, 1], s=0.15, c='#BBBBBB', lw=0, rasterized=True)
for t, g in gt.items(): ax.add_patch(Polygon(corners(g), closed=True, fill=False, ec=C_['gt'], lw=0.5))
for t, b in KF.items(): ax.add_patch(Polygon(corners(b), closed=True, fc=C_['kf'], ec=C_['kf'], alpha=0.55, lw=0.5))
for t, b in FILL.items(): ax.add_patch(Polygon(corners(b), closed=True, fc=C_['fill'], ec=C_['fill'], alpha=0.9, lw=0.6))
for t in term: ax.add_patch(Polygon(corners(KP[t]), closed=True, fill=False, ec=C_['term'], lw=0.8, ls=(0, (2, 1))))
ego = np.array(x['ego2global_translation'][:2])
ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.plot([cx - half + 1, cx - half + 6], [cy - half + 1]*2, 'k-', lw=1); ax.text(cx - half + 3.5, cy - half + 1.4, '5 m', ha='center', fontsize=5.5)
ax.set_title('(a) LiDAR, bird\'s-eye view', fontsize=6.5, pad=2)
for t, b in FILL.items():
    p = np.array(b['translation'][:2]); ax.annotate(str(t - idx[0] + LO), p, xytext=(p[0] - 0.9, p[1] - 1.6), fontsize=5, color=C_['fill'], ha='center')
from matplotlib.lines import Line2D
H = [Polygon([[0, 0]], fill=False, ec=C_['gt'], lw=0.6, label='ground truth'), Polygon([[0, 0]], fc=C_['kf'], alpha=0.55, label='tracker boxes'),
     Polygon([[0, 0]], fc=C_['fill'], label='filled by evaluator (frame)')] + ([Polygon([[0, 0]], fill=False, ec=C_['term'], ls=(0, (2, 1)), lw=0.8, label='own boxes after last detection')] if term else [])
fig.legend(handles=H, loc='lower right', bbox_to_anchor=(1.0, 0.0), ncol=2, fontsize=5.5, frameon=False, handlelength=1.2, columnspacing=0.8)
# (b) camera at the gap frame: choose the camera that sees the person
def box3d(b):
    w, l, h = b['size']; c = np.array([[l/2, w/2, 0], [l/2, -w/2, 0], [-l/2, -w/2, 0], [-l/2, w/2, 0]]); c = np.vstack([c - [0, 0, h/2], c + [0, 0, h/2]])
    return c @ Quaternion(b['rotation']).rotation_matrix.T + np.array(b['translation'])
def proj(P, cam):
    P = (P - cam['ego2global_translation']) @ Quaternion(cam['ego2global_rotation']).rotation_matrix
    P = (P - cam['sensor2ego_translation']) @ Quaternion(cam['sensor2ego_rotation']).rotation_matrix
    if (P[:, 2] < 0.5).any(): return None
    q = P @ np.array(cam['cam_intrinsic']).T; return q[:, :2]/q[:, 2:]
best = None
for name, cam in x['cams'].items():
    q = proj(box3d(gt[mid]), cam)
    if q is None: continue
    m = ((0 < q[:, 0]) & (q[:, 0] < 1600) & (0 < q[:, 1]) & (q[:, 1] < 900)).mean()
    if best is None or m > best[3]: best = (name, cam, q, m)
name, cam, q, _ = best; print('camera coverage', best[3])
img = Image.open(D/cam['data_path'].replace('./data/nuscenes/', ''))
c0 = q.mean(0); hh = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))*1.25; hw = hh*1.43
x0, x1 = max(0, c0[0] - hw), min(1600, c0[0] + hw); y0, y1 = max(0, c0[1] - hh), min(900, c0[1] + hh)
bx = fig.add_axes([0.45, 0.27, 0.55, 0.66]); bx.set_anchor('NE'); bx.imshow(img); bx.set_xlim(x0, x1); bx.set_ylim(y1, y0); bx.set_xticks([]); bx.set_yticks([])
E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
for P, col, ls in ((box3d(gt[mid]), C_['gt'], '-'), (box3d(FILL[mid]), C_['fill'], '-')):
    qq = proj(P, cam)
    for i, j in E: bx.plot(qq[[i, j], 0], qq[[i, j], 1], color=col if col != C_['gt'] else 'white', lw=0.8 if col != C_['gt'] else 1.0, ls=ls)
bx.set_title('(b) camera, frame %d: no tracker box' % (mid - idx[0] + LO), fontsize=6.5, pad=2)
for ext in ('pdf', 'png'): fig.savefig(OUT/('fig_qualitative.' + ext), dpi=300)
print('camera', name, 'mid frame', mid - idx[0])
