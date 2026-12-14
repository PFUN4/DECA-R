"""Qualitative figures for Sec. V (own predicted boxes) and Sec. VII (a join of two false fragments), nuScenes val.
  render2.py term SCENE ID   Kalman tracker (deca_second_tracker_v1): detected frames from KF, own predicted boxes after
                             the last detection from KF_PRED (same tracker, same ids); owner = closest ground truth.
  render2.py join SCENE A B  released tracker (PCP-MV): fragments A and B joined by the rule linker (deca_gapfill_v1
                             VAL_HEUR) and the boxes the evaluator then interpolates between them (devkit v1.1.11 formula).
Everything drawn is read from the dataset and the saved submissions."""
import json, sys, pickle, numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from pyquaternion import Quaternion
from PIL import Image
R = Path('/home/local/data/friday'); D = R/'PCP-MV/data/nuscenes'; V = D/'v1.0-trainval'; OUT = Path(__file__).resolve().parent
MODE, SC = sys.argv[1], int(sys.argv[2])
frames = json.load(open(R/'PCP-MV/tools/nusc_tracking/res/frames_meta.json'))['frames']
toks, scene, si = [], [], -1
for f in frames: si += f['first']; toks.append(f['token']); scene.append(si)
idx = [i for i in range(len(toks)) if scene[i] == SC]; I0 = idx[0]
info = {x['token']: x for x in pickle.load(open(D/'nuscenes_infos_val.pkl', 'rb'))['infos']}
cat = {c['token']: c['name'] for c in json.load(open(V/'category.json'))}
inst = {i['token']: cat[i['category_token']] for i in json.load(open(V/'instance.json'))}
pos = {toks[i]: i for i in idx}
G = defaultdict(dict)
for a in json.load(open(V/'sample_annotation.json')):
    if a['sample_token'] in pos and inst[a['instance_token']].startswith('human.pedestrian'): G[a['instance_token']][pos[a['sample_token']]] = a
def trk(p, tid):
    res = json.load(open(p))['results']; return {i: r for i in idx for r in res[toks[i]] if r['tracking_name'] == 'pedestrian' and r['tracking_id'] == tid}
def d2(r, g): return float(np.hypot(*(np.array(r['translation'][:2]) - np.array(g['translation'][:2]))))
C_ = dict(gt='#666666', kf='#257DE0', kf2='#7B3FB8', fill='#F47230', term='#C0392B')
L = []                                                     # (frame, box, kind)
if MODE == 'term':
    TID = sys.argv[3]
    KF = trk(R/'deca_second_tracker_v1/KF/tracking_result.json', TID); KP = trk(R/'deca_second_tracker_v1/KF_PRED/tracking_result.json', TID)
    last = max(KF); term = sorted(t for t in KP if t > last)
    own = min(G, key=lambda k: np.mean([d2(KF[t], G[k][t]) if t in G[k] else 9 for t in KF]))
    L += [(t, b, 'kf') for t, b in KF.items()] + [(t, KP[t], 'term') for t in term]
    gts = {own: G[own]}; lo, hi = min(KF), max(term)
    rep = dict(drift={t - I0: round(d2(KP[t], G[own][t]), 2) if t in G[own] else None for t in term},
               other={t - I0: round(min([d2(KP[t], g[t]) for g in G.values() if t in g]), 2) for t in term})
    show = max(term, key=lambda t: (rep['drift'][t - I0] or 0) > 2 and t in G[own] and -t)   # first frame with drift > 2 m
    CANDS = [t for t in term if t in G[own] and d2(KP[t], G[own][t]) > 2]
    show = CANDS[0]; cam_boxes = [(G[own][show], 'gt'), (KP[show], 'term')]
    T2 = '(b) frame %d: own box %.1f m off' % (show - I0, d2(KP[show], G[own][show]))
    LEG = [('gt', 'ground truth'), ('kf', 'tracker boxes'), ('term', 'own boxes after last detection')]
else:
    A, B = sys.argv[3], sys.argv[4]
    base = R/'PCP-MV/tools/nusc_tracking/res/tracking_result.json'
    FA, FB = trk(base, A), trk(base, B); a, b = max(FA), min(FB)
    FILL = {}
    for t in range(a + 1, b):
        rr = (b - t)/(b - a); l_, r_ = FA[a], FB[b]
        FILL[t] = dict(translation=list((1 - rr)*np.array(l_['translation']) + rr*np.array(r_['translation'])), size=l_['size'],
                       rotation=list(Quaternion.slerp(Quaternion(l_['rotation']), Quaternion(r_['rotation']), rr).elements))
    L += [(t, x, 'kf') for t, x in FA.items()] + [(t, x, 'kf2') for t, x in FB.items()] + [(t, x, 'fill') for t, x in FILL.items()]
    lo, hi = min(FA), max(FB)
    allb = [x for _, x, _ in L]
    gts = {k: {t: g for t, g in v.items() if lo <= t <= hi} for k, v in G.items()}
    gts = {k: v for k, v in gts.items() if v and min(d2(x, g) for x in allb for g in v.values()) < 8}
    rep = dict(frag_a=[min(FA) - I0, a - I0], frag_b=[b - I0, max(FB) - I0], score=[round(float(np.mean([x['tracking_score'] for x in F.values()])), 3) for F in (FA, FB)],
               nearest_gt={t - I0: round(min([d2(x, g[t]) for g in G.values() if t in g], default=99), 2) for t, x, _ in L})
    show = max(FA, key=lambda t: FA[t]['tracking_score'])
    cam_boxes = [(FA[show], 'kf')] + [(g[show], 'gt') for g in gts.values() if show in g]
    T2 = '(b) frame %d: fragment A, no pedestrian' % (show - I0)
    LEG = [('gt', 'ground truth'), ('kf', 'fragment A'), ('kf2', 'fragment B'), ('fill', 'filled by evaluator')]
print(json.dumps(rep)); json.dump(rep, open(OUT/('example_%s.json' % MODE), 'w'), indent=1)
def corners(b):
    w, l = b['size'][0], b['size'][1]; yaw = Quaternion(b['rotation']).yaw_pitch_roll[0]
    c = np.array([[l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]]); Rm = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return c @ Rm.T + np.array(b['translation'][:2])
def box3d(b):
    w, l, h = b['size']; c = np.array([[l/2, w/2, 0], [l/2, -w/2, 0], [-l/2, -w/2, 0], [-l/2, w/2, 0]]); c = np.vstack([c - [0, 0, h/2], c + [0, 0, h/2]])
    return c @ Quaternion(b['rotation']).rotation_matrix.T + np.array(b['translation'])
def proj(P, cam):
    P = (P - cam['ego2global_translation']) @ Quaternion(cam['ego2global_rotation']).rotation_matrix
    P = (P - cam['sensor2ego_translation']) @ Quaternion(cam['sensor2ego_rotation']).rotation_matrix
    if (P[:, 2] < 0.5).any(): return None
    q = P @ np.array(cam['cam_intrinsic']).T; return q[:, :2]/q[:, 2:]
def covf(b, cam):
    q = proj(box3d(b), cam)
    return 0.0 if q is None else ((0 < q[:, 0]) & (q[:, 0] < 1600) & (0 < q[:, 1]) & (q[:, 1] < 900)).mean()
if MODE == 'term':
    def score(t):
        xx = info[toks[t]]; return max(min(covf(G[own][t], c), covf(KP[t], c)) for c in xx['cams'].values())
    show = max(CANDS, key=score); cam_boxes = [(G[own][show], 'gt'), (KP[show], 'term')]
    T2 = '(b) frame %d: own box %.1f m off' % (show - I0, d2(KP[show], G[own][show]))
x = info[toks[show]]
pts = np.fromfile(str(D/x['lidar_path'].replace('./data/nuscenes/', '')), dtype=np.float32).reshape(-1, 5)[:, :3]
pts = pts @ Quaternion(x['lidar2ego_rotation']).rotation_matrix.T + x['lidar2ego_translation']
pts = pts @ Quaternion(x['ego2global_rotation']).rotation_matrix.T + x['ego2global_translation']
pts = pts[pts[:, 2] > x['ego2global_translation'][2] - 1.6]
allp = np.array([b['translation'][:2] for _, b, _ in L])
cx, cy = allp.mean(0); half = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]))/2 + 3
plt.rcParams.update({'font.size': 6.5, 'font.family': 'serif'}); fig = plt.figure(figsize=(3.5, 2.05))
ax = fig.add_axes([0.0, 0.0, 0.43, 1.0])
m = (abs(pts[:, 0] - cx) < half) & (abs(pts[:, 1] - cy) < half)
ax.scatter(pts[m, 0], pts[m, 1], s=0.15, c='#BBBBBB', lw=0, rasterized=True)
for k, v in gts.items():
    for t, g in v.items():
        if lo - 2 <= t <= hi: ax.add_patch(Polygon(corners(g), closed=True, fill=False, ec=C_['gt'], lw=0.5))
ST = dict(kf=dict(fc=C_['kf'], ec=C_['kf'], alpha=0.55, lw=0.5), kf2=dict(fc=C_['kf2'], ec=C_['kf2'], alpha=0.55, lw=0.5),
          fill=dict(fc=C_['fill'], ec=C_['fill'], alpha=0.9, lw=0.6), term=dict(fill=False, ec=C_['term'], lw=0.8, ls=(0, (2, 1))))
for t, b, k in L: ax.add_patch(Polygon(corners(b), closed=True, **ST[k]))
ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.plot([cx - half + 1, cx - half + 3], [cy - half + 1]*2, 'k-', lw=1); ax.text(cx - half + 2, cy - half + 1.3, '2 m', ha='center', fontsize=5.5)
ax.set_title('(a) LiDAR, bird\'s-eye view', fontsize=6.5, pad=2)
LEG = [e for e in LEG if e[0] != 'gt' or any(gts.values())]
H = [Polygon([[0, 0]], fill=False, ec=C_['gt'], lw=0.6, label=n) if k == 'gt' else Polygon([[0, 0]], label=n, **ST[k]) for k, n in LEG]
fig.legend(handles=H, loc='lower right', bbox_to_anchor=(1.0, 0.0), ncol=2, fontsize=5.5, frameon=False, handlelength=1.2, columnspacing=0.8)
best = None
for name, cam in x['cams'].items():
    cov = min(covf(b, cam) for b, _ in cam_boxes[:2])
    if best is None or cov > best[3]: best = (name, cam, None, cov)
name, cam, q, cov = best; print('camera', name, 'coverage (worst of the two boxes)', cov, 'frame', show - I0)
img = Image.open(D/cam['data_path'].replace('./data/nuscenes/', ''))
Q = np.vstack([proj(box3d(b), cam) for b, _ in cam_boxes if proj(box3d(b), cam) is not None])
c0 = (Q.min(0) + Q.max(0))/2; hh = max(np.ptp(Q[:, 1]), np.ptp(Q[:, 0])/1.43)*0.85; hw = hh*1.43
bx = fig.add_axes([0.45, 0.27, 0.55, 0.66]); bx.set_anchor('NE'); bx.imshow(img)
bx.set_xlim(max(0, c0[0] - hw), min(1600, c0[0] + hw)); bx.set_ylim(min(900, c0[1] + hh), max(0, c0[1] - hh)); bx.set_xticks([]); bx.set_yticks([])
E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
for b, k in cam_boxes:
    qq = proj(box3d(b), cam); print('draw', k, None if qq is None else qq.min(0).round(), None if qq is None else qq.max(0).round())
    if qq is None: continue
    col = 'white' if k == 'gt' else C_[k]
    for i, j in E: bx.plot(qq[[i, j], 0], qq[[i, j], 1], color=col, lw=0.9, ls=(0, (2, 1)) if k == 'term' else '-')
bx.set_title(T2, fontsize=6.5, pad=2)
for ext in ('pdf', 'png'): fig.savefig(OUT/('fig_qual_%s.%s' % (MODE, ext)), dpi=300)
