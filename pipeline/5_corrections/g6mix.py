"""generator 6: share a of the first recipe (G6a) per table from the unlabelled test rows (posterior mean, flat prior), and the log ratio of the corrected mixture to the half-half mixture of the copies; test file with the correction applied.  python out/g6mix.py COMPO RUN BASE NAME"""

import sys

a_ = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
import glob
from common_i import *

CO, RUN, B, N = a_
K = pd.read_pickle(f'out/compo3_{CO}.pkl')
H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')
A = dict(pd.read_pickle(f'out/build21_a24{B}.pkl'))
G = np.linspace(0, 1, 21)
s = []
O = {}
for f in sorted(glob.glob('out/g4llr/v6_T*.pkl')):
    t = f[-7:-4]
    z = pd.read_pickle(f)
    te = load(t)[1]
    nT = len(te)
    n = np.r_[nT - float(K[t]['S']), np.asarray(K[t]['n'], float)]
    D = pd.DataFrame(np.asarray(H[t][1], float), index=H[t][0]).loc['test']
    D = D[~D.index.duplicated()].reindex(te.row_id.values).values
    Q = D + np.log(np.maximum(n, 1e-3) / nT)
    p = np.exp(Q - np.logaddexp.reduce(Q, 1)[:, None])[:, 6]
    pB = pd.Series(z['pB'], index=z['test']).reindex(te.row_id.values).values
    L = np.array([np.log1p(p * (2 * (a * (1 - pB) + (1 - a) * pB) - 1)).sum() for a in G])
    w = np.exp(L - L.max())
    w /= w.sum()
    a = float((w * G).sum())
    lr = lambda q: np.log(2 * (a * (1 - q) + (1 - a) * q))
    O[t] = a
    s.append(f'{t} a {a:.2f} gain {L.max():+.1f}')
    ix, M = A[t][0], np.asarray(A[t][1], float).copy()
    src = ix.get_level_values(0).values.astype(str)
    rid = ix.get_level_values(1).values
    m = {**dict(zip(z['test'], lr(z['pB']))), **(dict(zip(z['lab'], lr(z['pBL']))) if len(z['lab']) else {})}
    M[:, 6] += np.array([m.get(r, 0.0) for r in rid])
    A[t] = (ix, M, *A[t][2:])
print(' | '.join(s))
pd.to_pickle(A, f'out/build21_a24{N}.pkl')
pd.to_pickle(O, 'out/g6a_share.pkl')
