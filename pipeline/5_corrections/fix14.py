"""pair models G1-G4 trained on the old copies (g14f.py, g14x.py before 28 Dec 11:30): the corrections of the two generators as for the finished posterior; then the mixture with the models trained on the right copies.
python fix14.py OUT NEWFOLDERS OLDFOLDERS WOLD      z = (1-WOLD)*mean(new) + WOLD*mean(old + correction); a table without a new model gets the corrected old one      env as tiltfin.py (W1, T1, W4, W4F)"""

import sys, os

a = sys.argv[1:]
os.environ['TPARTS'] = '1+4'
sys.argv = ['x']
from tiltfin import *

O, NEW, OLD, WO = a[0], a[1].split('+'), a[2].split('+'), float(a[3])
os.makedirs(O, exist_ok=True)
o = []


def rd(d, t, fix):
    f = f'{d}/{t}.pkl'
    if not os.path.exists(f):
        return None
    R = pd.read_pickle(f)
    nT = len(load(t)[1])
    rid = np.asarray(R['rid']).astype(str)
    ix = pd.MultiIndex.from_arrays([np.r_[np.repeat('test', nT), np.repeat('L', len(rid) - nT)], rid])
    z = np.asarray(R['z'], float)
    if fix:
        C = corr(t, ix)[0]
        z = z + C[:, 1] - C[:, 4]
    return R, ix, z


for t in TABLES:
    A = [x for x in (rd(d, t, False) for d in NEW) if x]
    B = [x for x in (rd(d, t, True) for d in OLD) if x]
    if not A and not B:
        continue
    R, ix, _ = (A or B)[0]
    m = lambda V: np.mean([pd.Series(z, index=i)[~i.duplicated()].reindex(ix).values for _, i, z in V], 0)
    w = WO if A and B else float(not A)
    z = (0 if w == 1 else (1 - w) * m(A)) + (0 if w == 0 else w * m(B))
    q = dict(R)
    q['z'] = z
    pd.to_pickle(q, f'{O}/{t}.pkl')
    o.append(f'{t}:{len(A)}+{len(B)}')
    if A and B and os.environ.get('SHOW'):
        x, y = m(A), m(B)
        print(
            t,
            'sd new %.2f old corrected %.2f correlation %.3f'
            % (np.nanstd(x), np.nanstd(y), np.corrcoef(np.nan_to_num(x), np.nan_to_num(y))[0, 1]),
        )
print('pair models', len(o), ' '.join(o))
