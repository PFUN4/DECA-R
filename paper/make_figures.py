"""Builds every data figure of the paper from the committed results/*/summary.json files.
Run after any result changes:  python paper/make_figures.py   (writes paper/figures/*.pdf)
Style: IEEE/RA-L print. Column width 3.5 in, two-column width 7.16 in, 8 pt text, Times-like serif.
Colour: at most two categorical hues per panel (validated: blue #257de0, orange #f47230; CVD dE 26.6), more series
are faceted; every series is also direct-labelled or marker-coded, so identity is never colour alone."""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]; RES = REPO/'results'; FIG = Path(__file__).resolve().parent/'figures'
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
COL, TWO = 3.5, 7.16
CLASSES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
def load(name): return json.load(open(RES/name/'summary.json'))
def ci(b): return b['delta'], b['ci95'][0], b['ci95'][1]
def zero(ax, axis='x'):
    (ax.axvline if axis == 'x' else ax.axhline)(0, color=INK2, lw=0.6, zorder=0)
def grid(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
def save(fig, name):
    fig.savefig(FIG/(name + '.pdf'), metadata={'CreationDate': None})   # deterministic bytes
    if os.environ.get('PREVIEW_DIR'): fig.savefig(Path(os.environ['PREVIEW_DIR'])/(name + '.png'), dpi=220)
    plt.close(fig); print('wrote', FIG/(name + '.pdf'))

A, Bd, FP = load('deca_second_tracker_v1'), load('deca_second_detector_v1'), load('deca_fastpoly_v1')
PUBT = [(n, k, json.load(open(RES/'deca_published_trackers_v1'/k/'summary.json')))   # published trackers, CenterPoint
        for k, n in (('PM', 'Poly-MOT'), ('ST', 'SimpleTrack'), ('MC', 'MCTrack'))
        if (RES/'deca_published_trackers_v1'/k/'summary.json').exists()]

# ---------------------------------------------------------------- Fig. 2: devkit gap-filling gain, I1 - I0
rows = [('Released greedy · PCP-MV', A['bootstrap']['BASE_I1 - BASE_I0']['mean']),
        ('Kalman · PCP-MV', A['bootstrap']['KF_I1 - KF_I0']['mean']),
        ('Fast-Poly · CenterPoint', FP['bootstrap']['FP_I1 - FP_I0']['mean']),
        ('Released greedy · CenterPoint', Bd['bootstrap']['PUB_I1 - PUB_I0']['mean']),
        ('Kalman · CenterPoint', Bd['bootstrap']['KF_I1 - KF_I0']['mean'])]
if (RES/'deca_3dmotformer_v1'/'summary.json').exists():
    rows.append(('3DMOTFormer · CenterPoint', load('deca_3dmotformer_v1')['bootstrap']['MF_I1 - MF_I0']['mean']))
rows += [(n + ' · CenterPoint', S['bootstrap']['%s_I1 - %s_I0' % (k, k)]['mean']) for n, k, S in PUBT]
fig, ax = plt.subplots(figsize=(COL, 0.3*len(rows) + 0.05))
for y, (lab, b) in enumerate(rows[::-1]):
    d, lo, hi = ci(b); sig = lo > 0
    ax.plot([lo, hi], [y, y], color=BLUE, lw=1.5, solid_capstyle='round', zorder=2)
    ax.plot(d, y, 'o', ms=5, mfc=BLUE if sig else 'white', mec=BLUE, mew=1.2, zorder=3)
    ax.text(hi + 0.08, y, '%+.2f' % d, va='center', ha='left', color=INK, fontsize=7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
zero(ax); grid(ax); ax.set_xlim(-0.4, 4.4)
ax.set_xlabel(r'$\Delta$AMOTA, interpolation on $-$ off (points, mean of 7 classes)')
ax.tick_params(axis='y', length=0)
save(fig, 'fig_gapfill')

# ---------------------------------------------------------------- Fig. 3: own gap predictions vs devkit, per class
sets = [('PCP-MV detections', A['bootstrap']['KF_PRED_I1 - KF_I1'], BLUE, 'o', -0.17),
        ('CenterPoint detections', Bd['bootstrap']['KF_PRED_I1 - KF_I1'], ORANGE, 's', 0.17)]
names = CLASSES + ['mean']
fig, ax = plt.subplots(figsize=(COL, 1.9))
for lab, b, c, m, off in sets:
    for i, k in enumerate(names):
        d, lo, hi = ci(b[k]); y = len(names) - 1 - i + off
        ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle='round', zorder=2)
        ax.plot(d, y, m, ms=4.5, color=c, mec='white', mew=0.6, zorder=3, label=lab if i == 0 else None)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names[::-1]); ax.tick_params(axis='y', length=0)
ax.get_yticklabels()[0].set_fontweight('bold')
ax.axhline(0.5, color=GRID, lw=0.6)
zero(ax); grid(ax)
ax.set_xlabel(r'$\Delta$AMOTA, own gap predictions $-$ gaps left empty (points)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1, borderaxespad=0.1)
save(fig, 'fig_ownpred')

# ---------------------------------------------------------------- Fig. 4: linker identity effect vs threshold
X = load('deca_hota_idf1_cross_v1'); thr = np.array(X['thresholds'])
pairs = [('CP_PUB_RULE - CP_PUB', 'Released greedy · CenterPoint'), ('CP_FP_RULE - CP_FP', 'Fast-Poly · CenterPoint'),
         ('PM_KF_RULE - PM_KF', 'Kalman · PCP-MV'), ('CP_KF_RULE - CP_KF', 'Kalman · CenterPoint')]
mets = [('AssA', r'$\Delta$AssA'), ('IDF1', r'$\Delta$IDF1')]
fig, axs = plt.subplots(2, 4, figsize=(TWO, 2.6), sharex=True, sharey='row')
for r, (m, ml) in enumerate(mets):
    for c, (key, title) in enumerate(pairs):
        ax = axs[r, c]
        for i, col, mk, lab in ((1, BLUE, 'o', 'interp. on'), (0, ORANGE, 's', 'interp. off')):
            sw = X['sweep']['I%d|%s' % (i, key)]
            ax.plot(thr, [sw['%.2f' % t][m] for t in thr], '-', color=col, lw=1.2, marker=mk, ms=3, mec='white', mew=0.4, label=lab)
        zero(ax, 'y'); grid(ax, 'y')
        if r == 0: ax.set_title(title, color=INK)
        if c == 0: ax.set_ylabel(ml + ' (points)')
        if r == 1: ax.set_xlabel('score threshold')
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.6)
for ax in axs[1]: ax.set_ylim(-2.0, 1.2)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.4)
save(fig, 'fig_linker_sweep')

# ================================================================ tables (paper/tables/*.tex, booktabs, IEEE style)
TAB = Path(__file__).resolve().parent/'tables'; TAB.mkdir(exist_ok=True)
def pm(x):
    x = round(x, 2) + 0.0
    return ('$+%.2f$' if x >= 0 else '$-%.2f$') % abs(x)
def cis(b): return '[%s, %s]' % (pm(b['ci95'][0]), pm(b['ci95'][1]))
def sig(b, s): return (r'$\mathbf{%s}$' % s.strip('$')) if (b['ci95'][0] > 0 or b['ci95'][1] < 0) else s
def amota(S, arm): return '%.2f' % (100*S['point'][arm]['mean'])
def write_tab(name, body):
    (TAB/(name + '.tex')).write_text(body); print('wrote', TAB/(name + '.tex'))
MF = load('deca_3dmotformer_v1') if (RES/'deca_3dmotformer_v1'/'summary.json').exists() else None
# Table: interpolation on/off
rows = [('Released greedy', 'PCP-MV', A, 'BASE'), ('Kalman', 'PCP-MV', A, 'KF'), ('Fast-Poly', 'CenterPoint', FP, 'FP'),
        ('Released greedy', 'CenterPoint', Bd, 'PUB'), ('Kalman', 'CenterPoint', Bd, 'KF')]
if MF: rows.append(('3DMOTFormer', 'CenterPoint', MF, 'MF'))
rows += [(n, 'CenterPoint', S, k) for n, k, S in PUBT]
t = [r'\begin{tabular}{llcccc}', r'\toprule', r'Tracker & Detections & On & Off & $\Delta$ & 95\% CI \\', r'\midrule']
for trk, det, S, arm in rows:
    b = S['bootstrap']['%s_I1 - %s_I0' % (arm, arm)]['mean']
    t.append(r'%s & %s & %s & %s & %s & %s \\' % (trk, det, amota(S, arm + '_I1'), amota(S, arm + '_I0'), sig(b, pm(b['delta'])), cis(b)))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_gapfill', '\n'.join(t) + '\n')
# Table: own gap predictions
t = [r'\begin{tabular}{lccc}', r'\toprule', r'Detections & $\Delta$ (mean) & 95\% CI & Pedestrian \\', r'\midrule']
for det, S in (('PCP-MV', A), ('CenterPoint', Bd)):
    b = S['bootstrap']['KF_PRED_I1 - KF_I1']
    t.append(r'%s & %s & %s & %s \\' % (det, sig(b['mean'], pm(b['mean']['delta'])), cis(b['mean']), pm(b['pedestrian']['delta'])))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_ownpred', '\n'.join(t) + '\n')
# Table: linker, AMOTA and identity metrics (interpolation on)
link = [('Released greedy', 'PCP-MV', A['bootstrap']['RULE_I1 - BASE_I1']['mean'], None),
        ('Released greedy', 'CenterPoint', Bd['bootstrap']['PUB_RULE_I1 - PUB_I1']['mean'], 'CP_PUB_RULE - CP_PUB'),
        ('Fast-Poly', 'CenterPoint', FP['bootstrap']['FP_RULE_I1 - FP_I1']['mean'], 'CP_FP_RULE - CP_FP'),
        ('Kalman', 'PCP-MV', A['bootstrap']['KF_RULE_I1 - KF_I1']['mean'], 'PM_KF_RULE - PM_KF'),
        ('Kalman', 'CenterPoint', Bd['bootstrap']['KF_RULE_I1 - KF_I1']['mean'], 'CP_KF_RULE - CP_KF')]
H = load('deca_hota_idf1_v1')
t = [r'\begin{tabular}{llcccc}', r'\toprule', r'Tracker & Detections & AMOTA & HOTA & AssA & IDF1 \\', r'\midrule']
for trk, det, b, key in link:
    if key is None: hb = H['bootstrap']['common|I1|HEUR - BASE']
    else: hb = X['bootstrap']['I1|' + key]
    t.append(r'%s & %s & %s & %s & %s & %s \\' % (trk, det, sig(b, pm(b['delta'])), *[sig(hb[m], pm(hb[m]['delta'])) for m in ('HOTA', 'AssA', 'IDF1')]))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_linker', '\n'.join(t) + '\n')
# Table: ranking reversal (same detections, interpolation on vs off)
def ranks(entries):
    on = sorted(entries, key=lambda e: -e[1]); off = sorted(entries, key=lambda e: -e[2])
    return {e[0]: (on.index(e) + 1, off.index(e) + 1) for e in entries}
def mean_pt(S, arm): return 100*S['point'][arm]['mean']
groups = [('PCP-MV', [('Released greedy', A, 'BASE'), ('Kalman', A, 'KF'), ('Kalman + own gap boxes', A, 'KF_PRED'),
                      ('Kalman + linker', A, 'KF_RULE')]),
          ('CenterPoint', [('Released greedy', Bd, 'PUB'), ('Released greedy + linker', Bd, 'PUB_RULE'), ('Kalman', Bd, 'KF'),
                           ('Kalman + own gap boxes', Bd, 'KF_PRED'), ('Kalman + linker', Bd, 'KF_RULE'),
                           ('Fast-Poly', FP, 'FP'), ('Fast-Poly + linker', FP, 'FP_RULE')] + ([('3DMOTFormer', MF, 'MF'), ('3DMOTFormer + linker', MF, 'MF_RULE')] if MF else [])
                          + [e for n, k, S in PUBT for e in ((n, S, k), (n + ' + linker', S, k + '_RULE'))])]
t = [r'\begin{tabular}{lcccc}', r'\toprule', r'Tracker & On & Rank & Off & Rank \\']
for det, ents in groups:
    E = [(n, mean_pt(S, a + '_I1'), mean_pt(S, a + '_I0')) for n, S, a in ents]; R = ranks(E)
    t += [r'\midrule', r'\multicolumn{5}{l}{\emph{%s detections}} \\' % det]
    for n, on, off in E:
        r1, r0 = R[n]; mk = (lambda r: r'\textbf{%d}' % r) if r1 != r0 else str
        t.append(r'%s & %.2f & %s & %.2f & %s \\' % (n, on, mk(r1), off, mk(r0)))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_ranking', '\n'.join(t) + '\n')
# Table: reach/quality decomposition of the oracles (released tracker, PCP-MV)
DC = load('deca_allclass_decomposition_v1')
order = ['car', 'pedestrian', 'bus', 'motorcycle', 'bicycle', 'truck', 'trailer']
t = [r'\begin{tabular}{lccccc}', r'\toprule', r'Class & Base & \multicolumn{2}{c}{Perfect identity} & Join & Drop false \\',
     r' & AMOTA & Reach & Quality & fragments & boxes \\', r'\midrule']
for c in order:
    oi, mg, dr = DC['decomposition']['ORACLE_ID'][c], DC['decomposition']['MERGE'][c], DC['decomposition']['DROP'][c]
    t.append(r'%s & %.2f & %s & %s & %s & %s \\' % (c.capitalize(), 100*DC['metrics']['BASE'][c]['amota'], pm(oi['reach']),
                                                   pm(oi['quality']), pm(mg['delta']), pm(dr['delta'])))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_decomp', '\n'.join(t) + '\n')
# Table: the same decomposition for Fast-Poly and 3DMOTFormer (CenterPoint detections)
if (RES/'deca_allclass_decomposition_v2'/'summary.json').exists():
    D2 = load('deca_allclass_decomposition_v2')
    t = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{Fast-Poly} & \multicolumn{3}{c}{3DMOTFormer} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Class & Reach & Quality & Drop & Reach & Quality & Drop \\', r'\midrule']
    for c in order:
        cells = []
        for k in ('FP', 'MF'):
            oi, dr = D2[k]['decomposition']['ORACLE_ID'][c], D2[k]['decomposition']['DROP'][c]
            cells += [pm(oi['reach']), pm(oi['quality']), pm(dr['delta'])]
        t.append(c.capitalize() + ' & ' + ' & '.join(cells) + r' \\')
    t += [r'\bottomrule', r'\end{tabular}']
    write_tab('tab_decomp_trackers', '\n'.join(t) + '\n')

# Table: which lever is larger, per system (tracker x detector)
if (RES/'deca_allclass_decomposition_v2'/'summary.json').exists():
    D2 = load('deca_allclass_decomposition_v2')
    SY = [('Released', 'PCP-MV', DC), ('Released', 'CenterPoint', D2['PUB']),
          ('Fast-Poly', 'CenterPoint', D2['FP']), ('3DMOTFormer', 'CenterPoint', D2['MF'])]
    SY += [(n, 'CenterPoint', D2[k]) for k, n in (('PM', 'Poly-MOT'), ('ST', 'SimpleTrack'), ('MC', 'MCTrack')) if k in D2]
    ab = ['Car', 'Ped.', 'Bus', 'Moto.', 'Bic.', 'Truck', 'Trail.']
    t = [r'\begin{tabular}{ll' + 'c' * len(order) + '}', r'\toprule',
         r'Tracker & Detector & ' + ' & '.join(ab) + r' \\', r'\midrule']
    for trk, det, S in SY:
        cells = []
        for c in order:
            i, d = S['decomposition']['ORACLE_ID'][c]['delta'], S['decomposition']['DROP'][c]['delta']
            cells.append(r'\textbf{I}' if i > d else 'D')
        t.append('%s & %s & %s \\\\' % (trk, det, ' & '.join(cells)))
    t += [r'\bottomrule', r'\end{tabular}']
    write_tab('tab_regime', '\n'.join(t) + '\n')
# Table: join types of the linkers (released tracker, PCP-MV val)
JK = json.load(open(RES/'deca_hota_idf1_v1'/'join_kinds.json'))
names = {'HEUR': 'Rule', 'LEARN20': r'Learned ($\tau{=}0.2$)', 'LEARNSEL': r'Learned ($\tau{=}0.13$)'}
t = [r'\begin{tabular}{lrrrrr}', r'\toprule', r'Linker & Joins & Same & Two & One & Both \\',
     r' & & object & objects & false & false \\', r'\midrule']
for k, n in names.items():
    if k not in JK: continue
    v = JK[k]['total']; tot = sum(v.values())
    t.append(r'%s & %d & %d & %d & %d & \textbf{%d} \\' % (n, tot, v['same'], v['diff_objects'], v['one_false'], v['both_false']))
t += [r'\bottomrule', r'\end{tabular}']
write_tab('tab_joins', '\n'.join(t) + '\n')

# ================================================================ camera-only detections (MonoDIS, StreamPETR)
CAMD = (('monodis', 'MonoDIS'), ('streampetr', 'StreamPETR'))
CAMT = (('Released greedy', '', 'PUB'), ('Kalman', '', 'KF'), ('Fast-Poly', '_fastpoly', 'FP'),
        ('Poly-MOT', '_published_PM', 'PM'), ('MCTrack', '_published_MC', 'MC'), ('SimpleTrack', '_published_ST', 'ST'))
if all((RES/('deca_camera_%s_v1' % d)).is_dir() for d, _ in CAMD):
    HC = {r['name']: r for r in json.load(open(RES/'holm_v1'/'summary.json'))['gapfill camera (I1 - I0)']}
    CS = {(d, k): load('deca_camera_%s_v1%s' % (d, sfx)) for d, _ in CAMD for _, sfx, k in CAMT}
    # Table: interpolation on/off on camera detections, both detectors side by side (table*)
    t = [r'\begin{tabular}{l' + 'cccc'*2 + '}', r'\toprule',
         r' & \multicolumn{4}{c}{MonoDIS} & \multicolumn{4}{c}{StreamPETR} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         r'Tracker & On & Off & $\Delta$ & 95\% CI & On & Off & $\Delta$ & 95\% CI \\', r'\midrule']
    for n, _, k in CAMT:
        cells = []
        for d, dn in CAMD:
            S = CS[(d, k)]; b = S['bootstrap']['%s_I1 - %s_I0' % (k, k)]['mean']
            dl = sig(b, pm(b['delta'])) + (r'$^\dagger$' if HC['%s / %s' % (n, dn)]['sig_holm'] else '')
            cells += [amota(S, k + '_I1'), amota(S, k + '_I0'), dl, cis(b)]
        t.append(n + ' & ' + ' & '.join(cells) + r' \\')
    t += [r'\bottomrule', r'\end{tabular}']
    write_tab('tab_camera', '\n'.join(t) + '\n')
    # Figure: gain from gap-filling on camera detections, one facet per detector
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, (d, dn) in zip(axs, CAMD):
        for y, (n, _, k) in enumerate(CAMT[::-1]):
            b = CS[(d, k)]['bootstrap']['%s_I1 - %s_I0' % (k, k)]['mean']; dd, lo, hi = ci(b); s_ = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=BLUE, lw=1.5, solid_capstyle='round', zorder=2)
            ax.plot(dd, y, 'o', ms=4.5, mfc=BLUE if s_ else 'white', mec=BLUE, mew=1.1, zorder=3)
        ax.set_title(dn); zero(ax); grid(ax); ax.set_xlim(-3.4, 1.6); ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(range(len(CAMT))); axs[0].set_yticklabels([n for n, _, _ in CAMT[::-1]])
    fig.supxlabel(r'$\Delta$AMOTA, interpolation on $-$ off (points)', fontsize=8, y=-0.12)
    save(fig, 'fig_camera')
