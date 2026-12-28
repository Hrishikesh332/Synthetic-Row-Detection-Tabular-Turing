"""Own weights of model groups in single tables for the attribution of an assembled run, in place: finished + sum lam_g (group - finished); the weights come from out/grpopt.py (label-free score of the unlabelled test rows with the known counts, chosen and scored on different halves, tables with a clear gain only).
python grpfin.py a24NAME WEIGHTS.pkl     models with outdated copies keep the odds of generator 1 (generator 2 in T08, T27) of the finished run"""

import os, sys

N, WF = sys.argv[1:3]
os.environ['GRPW'] = 'w3sub_v27f2 sub_v27f2 sub_v27f2'
sys.argv = ['x']
sys.path.insert(0, 'out')
sys.path.insert(0, '.')
import grpw as W
from grpw import *

PRE = os.environ.get('PRE14') == '1'
fam_ = lambda m: not m.startswith('rawnn')
if PRE:
    import tiltfin
f = f'out/build21_{N}.pkl'
A = dict(pd.read_pickle(f))
D = pd.read_pickle(WF)
o = []
for t, lam in D.items():
    ix, L = A[t][0], np.asarray(A[t][1], float).copy()
    tr, te = load(t)[:2]
    lr = tr[tr.label != 'real']
    ids = np.r_[te.row_id.values, lr.row_id.values].astype(str)
    X = pd.DataFrame(L, index=ix.get_level_values(1).values.astype(str))
    F = nm(X[~X.index.duplicated()].reindex(ids).values[:, 1:])
    n = np.asarray(K[t]['n'], float)
    M = F * (1 - sum(lam.values()))
    PC = (
        tiltfin.corr(
            t,
            pd.MultiIndex.from_arrays([np.r_[np.repeat('test', len(te)), np.repeat('L', len(lr))], ids]),
            {'1', '4', '6'},
        )[0][:, 1:]
        if PRE
        else 0
    )
    for g, l in lam.items():
        Z = []
        for m in W.G[g]:
            v = model(m if m.startswith('rawnn') else '@' + m, t, ids)
            if v is None:
                continue
            if PRE and fam_(m):
                v = v + PC
            v = nm(v)
            fam = 'rawnn' if m.startswith('rawnn') else m[:2]
            if fam not in NEW1 and n[0] > 5:
                v = swap(v, F, 0)
            if (
                t in ('T08', 'T27')
                and fam not in ('rawnn', 'q9', 'i9')
                and not (t == 'T27' and m.startswith('r9'))
            ):
                v = swap(v, F, 1)
            Z.append(v)
        M = M + l * nm(np.mean(Z, 0))
    M = nm(M)
    lv = np.logaddexp.reduce(X[~X.index.duplicated()].reindex(ids).values[:, 1:], 1)
    m = pd.DataFrame(M + lv[:, None], index=ids).reindex(ix.get_level_values(1).values.astype(str)).values
    assert np.isfinite(m).all(), t
    L[:, 1:] = m
    A[t] = (ix, L, *A[t][2:])
    o.append(t + ' ' + ' '.join(f'{g}:{l:g}' for g, l in lam.items()))
os.path.islink(f) and os.unlink(f)
pd.to_pickle(A, f)
print('own weights in', len(o), 'tables:', ' | '.join(o))
