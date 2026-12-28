"""P(real) of every test row from a finished run, in the order of the test table:  python out/mkpreal.py RUN OUT.pkl"""

import sys

sys.path.insert(0, '.')
from common_i import *

r, o = sys.argv[1:3]
H = pd.read_pickle(f'out/build21_h24{r}.pkl')
D = pd.read_pickle(f'out/build21_d24{r}.pkl')
K = pd.read_pickle(f'out/compo3_w3{r}.pkl')
W = pd.read_pickle('out/preal_w2.pkl')
R = {}
for t in D:
    ix, L = D[t][:2]
    k = ix.get_level_values(0).values == 'test'
    te = load(t)[1]
    T = k.sum()
    S = float(K[t]['S'])
    n = np.asarray(K[t]['n'], float)
    L = np.asarray(L, float)[k]
    w = np.r_[(T - S) / T, np.maximum(n, 0.05) / T]
    P = L - L.max(1, keepdims=True) + np.log(w)
    lo, hi = -9.0, 9.0
    for _ in range(60):
        m = (lo + hi) / 2
        Q = P.copy()
        Q[:, 0] += m
        q = np.exp(Q[:, 0] - np.logaddexp.reduce(Q, 1))
        lo, hi = (m, hi) if q.sum() < T - S else (lo, m)
    R[t] = (
        pd.Series(q, index=ix.get_level_values(1).values[k])
        .reindex(te.row_id.values)
        .values.astype(np.float32)
    )
    old = W[t]
    a = old > 0.725
    if t in ('T17', 'T27', 'T36', 'T23', 'T06', 'T30', 'T25', 'T13', 'T31'):
        print(
            t,
            'S',
            round(S),
            'shift %.2f' % m,
            '| rows the old model called real (cut .725):',
            int(a.sum()),
            'expected synthetic among them now %.1f' % (1 - R[t][a]).sum(),
            '| real rows left out %.1f' % R[t][~a].sum(),
        )
pd.to_pickle(R, o)
