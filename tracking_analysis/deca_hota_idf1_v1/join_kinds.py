"""Section 19 diagnostic: what kind of fragments do the val joins of deca_gapfill_v1 connect?
Rebuilds deca_gapfill_v1's tracks, candidates and model (by running deca_gapfill_v2/run.py up to its step-3b marker,
writing nothing into the experiment folders), re-links val with the hand-set rule and the learned model (TAU 0.2 and
deca_gapfill_v2's selected TAU), and classifies every join by the majority GT owners of its two fragments:
same object / two different objects / one fragment false / both fragments false.
Usage: join_kinds.py [--root PATH] -> deca_hota_idf1_v1/join_kinds.json"""
import os, sys, json, tempfile
from pathlib import Path
from collections import Counter
if '--root' in sys.argv:
    i = sys.argv.index('--root'); os.environ['TRACKING_ROOT'] = sys.argv[i + 1]; del sys.argv[i:i + 2]
ROOT = Path(os.environ.get('TRACKING_ROOT') or Path(__file__).resolve().parents[1]).resolve()
V2 = ROOT/'deca_gapfill_v2/run.py'; DEST = ROOT/'deca_hota_idf1_v1/join_kinds.json'
src = V2.read_text(); src = src[:src.index('# ================================================================== step 3b')]
tmp = tempfile.mkdtemp()
src = src.replace("OUT = _out('deca_gapfill_v2')", "OUT = Path(%r)" % tmp)
sys.argv = [str(V2)]; os.environ['TRACKING_ROOT'] = str(ROOT)
g = {'__file__': str(V2), '__name__': 'gapfill'}; exec(compile(src, str(V2), 'exec'), g)
def kinds(joins, major):
    k = Counter()
    for a, b in joins:
        ma, mb = major[a], major[b]
        k[a[1], 'same' if ma is not None and ma == mb else 'diff_objects' if ma is not None and mb is not None else
          'both_false' if ma is None and mb is None else 'one_false'] += 1
    return k
arms = [('HEUR', g['heur'](g['X_va']), 0.5), ('LEARN20', g['p_va'], 0.2)]
s2 = ROOT/'deca_gapfill_v2/summary.json'
if s2.exists() and json.load(open(s2))['tau'] != 0.2: arms.append(('LEARNSEL', g['p_va'], json.load(open(s2))['tau']))
out = {}
for name, p, tau in arms:
    _, j = g['link'](g['base_val']['results'], g['trk_va'], g['cand_va'], p, tau); k = kinds(j, g['maj_va'])
    T = ('same', 'diff_objects', 'one_false', 'both_false')
    out[name] = dict(tau=tau, total={t: sum(k[c, t] for c in g['CLASSES']) for t in T},
                     per_class={c: {t: k[c, t] for t in T} for c in g['CLASSES']})
    print(name, out[name]['total'], flush=True)
json.dump(out, open(DEST, 'w'), indent=1); print('WROTE', DEST)
