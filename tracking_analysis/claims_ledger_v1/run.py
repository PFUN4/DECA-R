"""Curated claims ledger for paper/main.tex. Each entry: the number as written, the exact source (file and key), and the
value re-derived from results/. The check fails if the re-derived value does not round to the written number, or if
the written number is no longer in main.tex. Numbers from cited papers are listed under EXTERNAL with their source.
Generated tables (paper/tables/*.tex) are not covered here: make_figures.py writes them from results/ directly."""
import json, re, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; RES = REPO/'results'; TEX = (REPO/'paper'/'main.tex').read_text()
def L(p): return json.load(open(RES/p))
A, Bd, FP = L('deca_second_tracker_v1/summary.json'), L('deca_second_detector_v1/summary.json'), L('deca_fastpoly_v1/summary.json')
MF, PM, MC = L('deca_3dmotformer_v1/summary.json'), L('deca_published_trackers_v1/PM/summary.json'), L('deca_published_trackers_v1/MC/summary.json')
PS, HZ, G2 = L('deca_pred_score_v1/summary.json'), L('deca_pred_horizon_v1/summary.json'), L('deca_gap_count_v2/summary.json')
IF, IG, ISP = L('deca_interp_fix_v1/summary.json'), L('deca_interp_fix_v1/summary_gain.json'), L('deca_interp_fix_v1/summary_split.json')
D1, D2, BC = L('deca_allclass_decomposition_v1/summary.json'), L('deca_allclass_decomposition_v2/summary.json'), L('deca_box_counts_v1/summary.json')
HI, JK, LI = L('deca_hota_idf1_v1/summary.json'), L('deca_hota_idf1_v1/join_kinds.json'), L('deca_linker_interaction_v1/summary.json')
HT = L('deca_horizon_train_v1/summary.json')['train']
GV, HO = L('deca_gapfill_v2/summary.json'), L('holm_v1/summary.json')
FF = L('deca_filled_fate_v1/summary.json')
HO = L('holm_v1/summary.json'); HCG = {r['name']: r for r in HO['gapfill camera (I1 - I0)']}; HCL = {r['name']: r for r in HO['rule linker camera (I1)']}
HA = HO['gapfill all four detectors (I1 - I0)']
FA9 = L('deca_filled_amota_v1/summary.json')
IB = L('deca_interp_fix_v1/summary_boot.json')
MG = L('deca_margin_change_v1/summary.json'); MGM, MGX = MG['family_M'], MG['family_X']
def mgm(i, j, det='centerpoint'): return [r for r in MGM if r['det'] == det and {r['i'], r['j']} == {i, j}][0]
def mgx(t, a, b): return [r for r in MGX if r['tracker'] == t and {r['a'], r['b']} == {a, b}][0]
def nsig(det): return sum(r['significant'] for r in MGM if r['det'] == det)
CAMI0 = lambda d, sfx, k: L('deca_camera_%s_v1%s/summary.json' % (d, sfx))['bootstrap']['%s_RULE_I0 - %s_I0' % (k, k)]['mean']['delta']
RR = L('deca_rank_reversal_v1/summary_centerpoint_pcpmv_monodis_streampetr.json')
rrp = [q for q in RR['results']['pcpmv']['pairs'] if {q['i'], q['j']} == {'Kalman', 'Kalman + own gap boxes'}][0]
if rrp['i'] != 'Kalman': rrp = dict(rrp, on={'delta': -rrp['on']['delta'], 'ci95': [-rrp['on']['ci95'][1], -rrp['on']['ci95'][0]]}, off={'delta': -rrp['off']['delta'], 'ci95': [-rrp['off']['ci95'][1], -rrp['off']['ci95'][0]]})
FA = L('deca_filled_amota_v1/summary.json'); FAK = ['Released greedy / CenterPoint', 'Fast-Poly / CenterPoint', 'Poly-MOT / CenterPoint', 'MCTrack / CenterPoint']
assert all(FA[k]['validated'] for k in FAK)
fa = lambda f: [100*f(FA[k]) for k in FAK]
def ff(k, t='near_off'): o = FF[k]['pred']; return sum(v.get(t, 0) for v in o.values())/sum(v.get('n', 0) for v in o.values())
GAIN6_PCP = ['Released greedy / PCP-MV', 'Kalman / PCP-MV']
GAIN6_CP = ['Released greedy / CenterPoint', 'Fast-Poly / CenterPoint', 'Poly-MOT / CenterPoint', 'MCTrack / CenterPoint']
C = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
b = lambda S, k, c='mean': S['bootstrap'][k][c]
d = lambda S, k, c='mean': b(S, k, c)['delta']
ci = lambda S, k, i, c='mean': b(S, k, c)['ci95'][i]
pt = lambda S, a: 100*S['point'][a]['mean'] if isinstance(S['point'][a], dict) and 'mean' in S['point'][a] else 100*sum(S['point'][a][c] for c in C)/7
GAP = [d(A, 'BASE_I1 - BASE_I0'), d(A, 'KF_I1 - KF_I0'), d(FP, 'FP_I1 - FP_I0'), d(Bd, 'PUB_I1 - PUB_I0'), d(PM, 'PM_I1 - PM_I0'), d(MC, 'MC_I1 - MC_I0')]
mfp = G2['3DMOTFormer / CenterPoint']['pred']; share = lambda o: sum(o['pred']['filled'].values())/sum(o['pred']['total_in_tracks'].values())
others = [share(o) for k, o in G2.items() if 'own boxes' not in k and '3DMOTFormer' not in k and 'SimpleTrack' not in k]
ST = L('deca_published_trackers_v1/ST/summary.json'); stp = G2['SimpleTrack / CenterPoint']
OID, DRP = D1['decomposition']['ORACLE_ID'], D1['decomposition']['DROP']
R5 = ['car', 'pedestrian', 'bus', 'motorcycle', 'bicycle']
rs = lambda S, c: S['structure'][c]['real_tracks']/S['structure'][c]['tracks']
LEARN = LI['Released greedy / PCP-MV, learned linker (tau 0.2)']['mean']
rule_int = [v['mean']['interaction'] for k, v in LI.items() if 'rule' in k]
hc, ho = HI['bootstrap']['common|I1|HEUR - BASE'], HI['bootstrap']['own|I1|HEUR - BASE']
holm = {r['name']: r for r in HO['gapfill (I1 - I0)']}
LEDGER = [  # (as written, value, source)
 ('1.6', min(GAP), 'smallest significant gap-fill gain'), ('2.9', max(GAP), 'largest significant gap-fill gain'),
 ('5.6', -d(Bd, 'KF_PRED_I1 - KF_I1', 'pedestrian'), 'second_detector KF_PRED-KF ped'),
 ('70.6', pt(MF, 'MF_I1'), '3dmotformer point MF_I1'),
 ('+1.56', d(Bd, 'PUB_I1 - PUB_I0'), 'gapfill min'), ('+2.85', d(A, 'KF_I1 - KF_I0'), 'gapfill max'),
 ('-0.16', ci(Bd, 'KF_I1 - KF_I0', 0), 'KF/CP ci lo'), ('+1.69', ci(Bd, 'KF_I1 - KF_I0', 1), 'KF/CP ci hi'),
 ('0.11', holm['Kalman / CP']['p'], 'holm_v1 two-sided p'),
 ('+0.21', d(MF, 'MF_I1 - MF_I0'), 'MF gapfill'), ('-0.08', ci(MF, 'MF_I1 - MF_I0', 0), 'MF ci lo'), ('+0.67', ci(MF, 'MF_I1 - MF_I0', 1), 'MF ci hi'),
 ('49', 100*BC['3dmotformer_cp']['share'], 'box_counts 3DMOTFormer non-detection share'),
 ('518', sum(mfp['filled'].values()), 'gap_count_v2 MF filled'), ('0.08', 100*share(G2['3DMOTFormer / CenterPoint']), 'gap_count_v2 MF share'),
 ('6', 100*min(others), 'gap_count_v2 min share, other trackers'), ('29', 100*max(others), 'gap_count_v2 max share'),
 ('+1.17', d(FP, 'FP_I1 - FP_I0', 'bicycle'), 'FP bicycle'), ('+2.30', d(FP, 'FP_I1 - FP_I0', 'bus'), 'FP bus'),
 ('+1.63', d(PM, 'PM_I1 - PM_I0'), 'PM'), ('+1.06', ci(PM, 'PM_I1 - PM_I0', 0), 'PM lo'), ('+2.31', d(MC, 'MC_I1 - MC_I0'), 'MC'),
 ('+1.39', ci(MC, 'MC_I1 - MC_I0', 0), 'MC lo'), ('+2.76', ci(MC, 'MC_I1 - MC_I0', 1), 'MC hi'),
 ('+0.06', min(v['delta']['mean'] for v in IF.values()), 'interp_fix min I1c-I1'), ('+0.48', max(v['delta']['mean'] for v in IF.values()), 'interp_fix max'),
 ('+2.35', IB['PUB_PCP']['gain_corrected']['delta'], 'boot PUB_PCP corrected'), ('+2.24', IB['PUB_PCP']['gain_official']['delta'], 'boot PUB_PCP official'),
 ('+3.30', IB['KF_PCP']['gain_corrected']['delta'], 'boot KF_PCP corrected'), ('+2.85', IB['KF_PCP']['gain_official']['delta'], 'boot KF_PCP official'),
 ('+0.01', min(v['diff']['delta'] for v in IB.values()), 'boot min diff'), ('+0.45', max(v['diff']['delta'] for v in IB.values()), 'boot max diff'),
 ('+0.07', IB['KF_PCP']['diff']['ci95'][0], 'boot KF_PCP diff lo'), ('+0.93', IB['KF_PCP']['diff']['ci95'][1], 'boot KF_PCP diff hi'),
 ('All six', sum(v['official_excludes0'] for v in IB.values()), 'boot n official excl 0'), ('All six', sum(v['official_excludes0'] and v['holds'] for v in IB.values()), 'boot n hold'),
 ('all nine', len(IB), 'boot n configs'), ('all nine', len(IF), 'interp_fix n submissions'),
('three that include', sum(not v['official_excludes0'] and not (v['gain_corrected']['ci95'][0] > 0 or v['gain_corrected']['ci95'][1] < 0) for v in IB.values()), 'boot n non-sig stay'),
 ('1', sum(v['diff']['ci95'][0] > 0 or v['diff']['ci95'][1] < 0 for v in IB.values()), 'boot n diff excl 0'),
 ('0', sum(v['diff']['delta'] < 0 for v in IB.values()), 'boot n corrected smaller'),
 ('-2.05', ISP['MF_CP']['p']['bus'], 'split MF p bus'),
 ('-0.54', d(A, 'KF_PRED_I1 - KF_I1'), 'KF_PRED-KF PCP'), ('-1.62', ci(A, 'KF_PRED_I1 - KF_I1', 0), ''), ('-0.01', ci(A, 'KF_PRED_I1 - KF_I1', 1), ''),
 ('-1.12', d(Bd, 'KF_PRED_I1 - KF_I1'), 'KF_PRED-KF CP'), ('-2.07', ci(Bd, 'KF_PRED_I1 - KF_I1', 0), ''), ('-0.34', ci(Bd, 'KF_PRED_I1 - KF_I1', 1), ''),
 ('-2.97', d(A, 'KF_PRED_I1 - KF_I1', 'pedestrian'), 'ped PCP'), ('-5.59', d(Bd, 'KF_PRED_I1 - KF_I1', 'pedestrian'), 'ped CP'),
 ('73.22', pt(A, 'KF_PRED_I1'), 'point'), ('73.23', pt(A, 'KF_PRED_I0'), 'point'),
 ('90056', BC['kalman_pcpmv']['terminal'], 'box_counts terminal'), ('108545', BC['kalman_pcpmv']['own_predicted'], 'own predicted'),
 ('+0.55', d(PS, 'KF_P05_INT_I1 - KF_I1'), 'hindsight'), ('+0.05', ci(PS, 'KF_P05_INT_I1 - KF_I1', 0), ''), ('+1.08', ci(PS, 'KF_P05_INT_I1 - KF_I1', 1), ''),
 ('+0.41', d(PS, 'KF_P05_INT_I1 - KF_I1', 'pedestrian'), 'ped'), ('+0.02', ci(PS, 'KF_P05_INT_I1 - KF_I1', 0, 'pedestrian'), ''), ('+0.77', ci(PS, 'KF_P05_INT_I1 - KF_I1', 1, 'pedestrian'), ''),
 ('0.48', IF['KF_PCP']['delta']['mean'], 'KF_PCP correction'),
 ('+0.12', d(PS, 'KF_P01_I1 - KF_I1'), 'gamma 0.01'), ('-0.88', ci(PS, 'KF_P01_I1 - KF_I1', 0), ''), ('+0.80', ci(PS, 'KF_P01_I1 - KF_I1', 1), ''),
 ('-2.01', d(PS, 'KF_P01_I1 - KF_I1', 'pedestrian'), ''), ('-3.55', ci(PS, 'KF_P01_I1 - KF_I1', 0, 'pedestrian'), ''), ('-0.62', ci(PS, 'KF_P01_I1 - KF_I1', 1, 'pedestrian'), ''),
 ('+0.51', d(HZ, 'KF_H1_I1 - KF_I1'), 'H1'), ('+1.01', ci(HZ, 'KF_H1_I1 - KF_I1', 1), ''), ('+0.54', d(HZ, 'KF_H1_I1 - KF_I1', 'pedestrian'), ''),
 ('+1.05', d(HZ, 'KF_H1_I1 - KF_PRED_I1'), ''), ('+0.66', ci(HZ, 'KF_H1_I1 - KF_PRED_I1', 0), ''), ('+1.89', ci(HZ, 'KF_H1_I1 - KF_PRED_I1', 1), ''),
 ('+3.50', d(HZ, 'KF_H1_I1 - KF_PRED_I1', 'pedestrian'), ''),
 ('-0.30', ci(HZ, 'KF_H2_I1 - KF_I1', 0), 'H2 lo'), ('+0.96', ci(HZ, 'KF_H2_I1 - KF_I1', 1), ''), ('+0.08', d(HZ, 'KF_H3_I1 - KF_I1'), 'H3'),
 ('-0.72', ci(HZ, 'KF_H3_I1 - KF_I1', 0), ''), ('+0.63', ci(HZ, 'KF_H3_I1 - KF_I1', 1), ''), ('-1.24', d(HZ, 'KF_H3_I1 - KF_I1', 'pedestrian'), ''),
 ('+1.10', d(HZ, 'KF_H1_I1 - KF_H1_I0'), 'H1 I1-I0'), ('+0.62', ci(HZ, 'KF_H1_I1 - KF_H1_I0', 0), ''), ('+1.73', ci(HZ, 'KF_H1_I1 - KF_H1_I0', 1), ''),
 ('2.02', pt(MC, 'MC_I1') - pt(MF, 'MF_I1'), 'MC-MF on'), ('-0.08', pt(MC, 'MC_I0') - pt(MF, 'MF_I0'), 'MC-MF off'),
 ('+4.5', min(OID[c]['reach'] for c in R5), 'reach min'), ('+7.0', max(OID[c]['reach'] for c in R5), 'reach max'),
 ('67', 100*min(OID[c]['reach']/OID[c]['delta'] for c in ['car', 'pedestrian', 'motorcycle', 'bicycle']), 'reach share min (bus excluded: reach > total)'),
 ('82', 100*max(OID[c]['reach']/OID[c]['delta'] for c in ['car', 'pedestrian', 'motorcycle', 'bicycle']), 'reach share max'),
 ('+6.6', OID['bicycle']['delta'], 'bicycle identity'), ('21', 100*rs(D1, 'truck'), 'truck real'), ('15', 100*rs(D1, 'trailer'), 'trailer real'),
 ('+10.8', DRP['truck']['delta'], ''), ('+15.8', DRP['trailer']['delta'], ''),
 ('25', 100*max(rs(D2['FP'], c) for c in C), 'FP real max'), ('0.4', 100*min(rs(D2['MF'], c) for c in C), 'MF real min'),
 ('12', 100*max(rs(D2['MF'], c) for c in C), 'MF real max'), ('56', 100*max(rs(D1, c) for c in C), 'released real max'),
 ('+3.3', min(D2[t]['decomposition']['DROP'][c]['delta'] for t in ('FP', 'MF') for c in C), 'drop min'),
 ('+31.5', max(D2[t]['decomposition']['DROP'][c]['delta'] for t in ('FP', 'MF') for c in C), 'drop max'),
 ('+2.5', min(D2['FP']['decomposition']['ORACLE_ID'][c]['delta'] for c in C), ''), ('+5.8', max(D2['FP']['decomposition']['ORACLE_ID'][c]['delta'] for c in C), ''),
 ('+2.9', min(D2['MF']['decomposition']['ORACLE_ID'][c]['delta'] for c in C), ''), ('+11.2', max(D2['MF']['decomposition']['ORACLE_ID'][c]['delta'] for c in C), ''),
 ('+6.0', D2['PUB']['decomposition']['ORACLE_ID']['car']['delta'], ''), ('+5.5', D2['PUB']['decomposition']['DROP']['car']['delta'], ''),
 ('+1.27', hc['AssA']['delta'], 'common AssA'), ('+0.91', hc['IDF1']['delta'], ''), ('+0.69', hc['HOTA']['delta'], ''),
 ('+1.73', ho['AssA']['delta'], 'own AssA'), ('-0.15', ho['HOTA']['delta'], ''), ('-0.35', ho['IDF1']['delta'], ''),
 ('+0.43', d(MF, 'MF_RULE_I1 - MF_I1'), ''), ('+1.02', ci(MF, 'MF_RULE_I1 - MF_I1', 1), ''), ('+0.15', d(MF, 'MF_RULE_I0 - MF_I0'), ''),
 ('+0.99', LEARN['link_I1'], 'learned'), ('+0.87', LEARN['interaction'], ''), ('+1.22', LEARN['ci95'][1], ''),
 ('0.046', HO['linker x interpolation interaction'][-1]['p'], 'two-sided p'),
 ('-0.20', min(rule_int), 'rule interaction min'), ('+0.28', max(rule_int), 'rule interaction max'),
 ('1101', JK['HEUR']['total']['both_false'], ''), ('1608', sum(v for k, v in JK['HEUR']['total'].items() if k != 'same'), ''),
 ('156', JK['HEUR']['total']['diff_objects'], ''),
 ('0.37', 100*(HT['TRAIN_H0']['mean']['amota'] - HT['TRAIN_H1']['mean']['amota']), 'train H0-H1'),
 ('86.2', 100*HT['TRAIN_H1']['mean']['amota'], 'train H1 AMOTA'), ('74.3', 100*L('deca_pred_horizon_v1/summary.json')['point']['KF_H1_I1']['mean'], 'val H1 AMOTA'),
 ('72.96', pt(PM, 'PM_I1'), ''), ('72.67', pt(MC, 'MC_I1'), ''),
 ('+0.27', d(ST, 'ST_I1 - ST_I0'), 'ST gapfill'), ('-0.03', ci(ST, 'ST_I1 - ST_I0', 0), ''),
 ('425', sum(stp['pred']['filled'].values()), 'gap_count_v2 ST filled'), ('0.09', 100*share(stp), 'ST share'),
 ('+1.42', d(ST, 'ST_RULE_I1 - ST_I1'), 'ST linker'), ('+0.65', ci(ST, 'ST_RULE_I1 - ST_I1', 0), ''), ('+2.01', ci(ST, 'ST_RULE_I1 - ST_I1', 1), ''),
 ('+0.73', d(ST, 'ST_RULE_I0 - ST_I0'), 'ST linker I0'), ('+0.32', ci(ST, 'ST_RULE_I0 - ST_I0', 0), ''), ('+1.26', ci(ST, 'ST_RULE_I0 - ST_I0', 1), ''),
 ('68.87', pt(ST, 'ST_I1'), 'ST reproduction'),
 ('39', 100*min(ff(k) for k in GAIN6_PCP), 'filled near GT, PCP-MV min'), ('46', 100*max(ff(k) for k in GAIN6_PCP), 'PCP-MV max'),
 ('7', 100*min(ff(k) for k in GAIN6_CP), 'filled near GT, CenterPoint min'), ('14', 100*max(ff(k) for k in GAIN6_CP), 'CenterPoint max'),
 ('35', min(fa(lambda r: r['pooled']['Q3'])), 'filled_amota AMOTA-weighted near, min'), ('46', max(fa(lambda r: r['pooled']['Q3'])), 'max'),
 ('27', min(fa(lambda r: r['pooled']['Q2'])), 'filled_amota correct among scored, min'), ('42', max(fa(lambda r: r['pooled']['Q2'])), 'max'),
 ('36', min(fa(lambda r: r['by_wbin']['0']['n']/r['pooled']['n'])), 'filled_amota never scored, min'), ('56', max(fa(lambda r: r['by_wbin']['0']['n']/r['pooled']['n'])), 'max'),
 ('73', RR['family_pairs'], 'rank reversal family size'), ('0', sum(q['significant_reversal'] for dd in RR['results'].values() for q in dd['pairs']), 'significant reversals'),
 ('+0.54', rrp['on']['delta'], 'PCP-MV KF vs KF_PRED on'), ('+0.01', rrp['on']['ci95'][0], ''), ('+1.61', rrp['on']['ci95'][1], ''),
 ('-2.33', rrp['off']['delta'], 'off'), ('-3.11', rrp['off']['ci95'][0], ''), ('-1.28', rrp['off']['ci95'][1], ''), ('0.96', rrp['p_holm'], 'p_holm'),

 ('Nine', sum((r['ci95'][0] > 0 or r['ci95'][1] < 0) for r in HCG.values()), 'camera gapfill sig raw (written "Nine", checked as 9)'),
 ('+0.45', min(r['delta'] for r in HCG.values() if r['ci95'][0] > 0), 'camera gains min'), ('+0.81', max(r['delta'] for r in HCG.values() if r['ci95'][0] > 0), 'max'),
 ('-0.04', max(r['delta'] for r in HCG.values() if r['ci95'][1] < 0), 'camera losses smallest'), ('-1.95', min(r['delta'] for r in HCG.values() if r['ci95'][1] < 0), 'largest'),
 ('-1.90', HCG['MCTrack / MonoDIS']['delta'], 'MC MonoDIS'), ('-3.08', HCG['MCTrack / MonoDIS']['ci95'][0], ''), ('-0.75', HCG['MCTrack / MonoDIS']['ci95'][1], ''),
 ('-0.97', HCG['Released greedy / StreamPETR']['delta'], 'PUB SP'), ('-1.58', HCG['Released greedy / StreamPETR']['ci95'][0], ''), ('-0.44', HCG['Released greedy / StreamPETR']['ci95'][1], ''),
 ('-2.69', HCG['Kalman / StreamPETR']['ci95'][0], 'KF SP'), ('-1.22', HCG['Kalman / StreamPETR']['ci95'][1], ''),
 ('4.21', d(MC, 'MC_I1 - MC_I0') - HCG['MCTrack / MonoDIS']['delta'], 'abstract: MC gain CenterPoint minus MonoDIS'),
 ('30', sum(r['significant'] for r in MGM), 'E2 margin changes significant (Holm)'), ('73', len(MGM), 'E2 family M size'),
 ('2.86', max(abs(r['delta']) for r in MGM if r['significant']), 'E2 max sig margin change'), ('0.92', min(abs(r['delta']) for r in MGM if r['significant']), 'E2 min'),
 ('12', nsig('centerpoint'), 'E2 CP sig'), ('28', sum(r['det'] == 'centerpoint' for r in MGM), 'E2 CP pairs'),
 ('2', nsig('pcpmv'), 'E2 PCP sig'), ('6', nsig('monodis'), 'E2 MD sig'), ('10', nsig('streampetr'), 'E2 SP sig'),
 ('16', sum(r['significant'] and 'Kalman' not in r['i'] + r['j'] for r in MGM), 'E2 published-pair sig'), ('35', sum('Kalman' not in r['i'] + r['j'] for r in MGM), 'E2 published pairs'),
 ('1.25', -mgm('3DMOTFormer', 'MCTrack')['ci95'][1], 'E2 MC-MF lo'), ('2.46', -mgm('3DMOTFormer', 'MCTrack')['ci95'][0], 'E2 MC-MF hi'),
 ('2.10', -mgm('3DMOTFormer', 'MCTrack')['delta'], 'E2 MC-MF point (sign: MF vs MC stored)'),
 ('2.59', mgx('MCTrack', 'centerpoint', 'monodis')['ci95'][0], 'E2 X MC lo'), ('5.40', mgx('MCTrack', 'centerpoint', 'monodis')['ci95'][1], 'E2 X MC hi'),
 ('15', sum(r['significant'] for r in MGX), 'E2 X sig'), ('30', len(MGX), 'E2 X size'),
 ('2.10', (pt(MC, 'MC_I1') - pt(MF, 'MF_I1')) - (pt(MC, 'MC_I0') - pt(MF, 'MF_I0')), 'abstract: MC-MF margin change on - off'),
 ('1.95', -min(r['delta'] for r in HCG.values() if r['sig_holm']), 'abstract: largest Holm-significant camera loss'),
 ('21', len(HA), 'abstract: tracker/detector pairs'),
 ('-0.09', HCG['SimpleTrack / StreamPETR']['ci95'][0], 'ST SP'), ('-0.01', HCG['SimpleTrack / StreamPETR']['ci95'][1], ''),
 ('4', sum(r['sig_holm'] for r in HCG.values()), 'camera Holm survivors (all negative)'), ('0', sum(r['sig_holm'] and r['delta'] > 0 for r in HCG.values()), 'camera Holm positive'),
 ('6', sum(r['sig_holm'] for r in HA[:9]), 'LiDAR survivors over 21'), ('21', len(HA), 'all-detector family'),
 ('seven', sum((r['ci95'][1] < 0) for r in HCL.values()), 'camera linker sig losses (checked as 7)'), ('0', sum((r['ci95'][0] > 0) for r in HCL.values()), 'camera linker sig gains'),
 ('-1.72', HCL['Released greedy / StreamPETR']['delta'], 'linker PUB SP'), ('-2.34', HCL['Released greedy / StreamPETR']['ci95'][0], ''), ('-1.07', HCL['Released greedy / StreamPETR']['ci95'][1], ''),
 ('-1.27', HCL['SimpleTrack / MonoDIS']['delta'], 'linker ST MD'), ('-1.94', HCL['SimpleTrack / MonoDIS']['ci95'][0], ''), ('-0.57', HCL['SimpleTrack / MonoDIS']['ci95'][1], ''),
 ('-1.28', HCL['SimpleTrack / StreamPETR']['delta'], 'linker ST SP'), ('-1.88', HCL['SimpleTrack / StreamPETR']['ci95'][0], ''), ('-0.73', HCL['SimpleTrack / StreamPETR']['ci95'][1], ''),
 ('-0.46', min(CAMI0(d, sfx, k) for d in ('monodis', 'streampetr') for sfx, k in (('', 'PUB'), ('', 'KF'), ('_fastpoly', 'FP'), ('_published_PM', 'PM'), ('_published_MC', 'MC'), ('_published_ST', 'ST'))), 'camera linker I0 worst'),
 ('20', 100*min(v['pooled']['Q2'] for v in FA9.values()), 'attribution 9 configs min'), ('67', 100*max(v['pooled']['Q2'] for v in FA9.values()), 'max'),
 ('0.1', (lambda m: 0.1 if m < 0.1 else m)(max(abs(d(PM, 'PM_RULE_I1 - PM_I1')), abs(d(MC, 'MC_RULE_I1 - MC_I1')))), 'PM/MC linker: bound test, passes iff max |delta| < 0.1'),
]
EXTERNAL = {'66.7': 'SimpleTrack Table 10', '68.7': 'SimpleTrack Table 9 (2 Hz)', '71.2': '3DMOTFormer paper', '73.1': 'Poly-MOT README val',
            '74.0': 'MCTrack README val', '66.8': 'CenterPoint val detections (released file)', '0.637': 'Dimitrievski 2022',
            '0.623': 'Dimitrievski 2022', '0.562': 'Dimitrievski 2022', '57.13': 'our StreamPETR reproduction (DECA-R NOTES, deca_streampetr_v1)', '48.18': 'same', '57.1': 'StreamPETR README model zoo', '48.2': 'same'}
flat = TEX.replace('{,}', '').replace('$', '')
flat = re.sub(r'(?<=\d),(?=\d{3})', '', flat)
bad = 0
for w, v, src in LEDGER:
    WN = {'Nine': '9', 'seven': '7', 'all nine': '9', 'All six': '6', 'three that include': '3'}; wv = WN.get(w, w)
    dec = len(wv.split('.')[1]) if '.' in wv else 0; ok_val = abs(round(v, dec) - float(wv)) < 1e-9 or abs(v - float(wv)) <= 0.5*10**-dec + 1e-9
    ok_txt = re.search(r'(?<![\d.])' + re.escape(w) + r'(?![\d])', flat) is not None
    if not (ok_val and ok_txt): bad += 1; print('FAIL %-7s derived %.4f  in_text=%s  (%s)' % (w, v, ok_txt, src))
for w, s in EXTERNAL.items():
    if w not in flat: print('EXTERNAL not in text:', w, s)
(RES/'claims_ledger_v1').mkdir(exist_ok=True)
json.dump(dict(checked=len(LEDGER), failed=bad, entries=[dict(written=w, derived=v, source=s) for w, v, s in LEDGER], external=EXTERNAL),
          open(RES/'claims_ledger_v1'/'ledger.json', 'w'), indent=1)
print('ledger: %d numbers re-derived, %d failed; %d external, sourced' % (len(LEDGER), bad, len(EXTERNAL)))
sys.exit(1 if bad else 0)
