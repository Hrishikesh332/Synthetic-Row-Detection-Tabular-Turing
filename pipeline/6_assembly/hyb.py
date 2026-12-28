"""Hybrid run for the composition: real against synthetic from the detection run, the split among the generators from the attribution run (whose real/synthetic balance is not usable).   python hyb.py DETRUN ATTRUN OUT"""

import sys
import common_i, pandas as pd, numpy as np

D, A = [pd.read_pickle(f'out/build21_{x}.pkl') for x in sys.argv[1:3]]
O = {}
for t in D:
    ix, L = D[t][:2]
    L = pd.DataFrame(L, index=ix)
    B = pd.DataFrame(A[t][1], index=A[t][0])
    B = B[~B.index.duplicated()].reindex(ix).values
    L = L.values
    L = L - np.logaddexp.reduce(L, 1)[:, None]
    g = B[:, 1:] - np.logaddexp.reduce(B[:, 1:], 1)[:, None]
    gd = L[:, 1:] - np.logaddexp.reduce(L[:, 1:], 1)[:, None]
    H = np.column_stack([L[:, 0], np.logaddexp.reduce(L[:, 1:], 1)[:, None] + g])
    r = list(D[t])
    r[1] = H
    O[t] = tuple(r)
pd.to_pickle(O, f'out/build21_{sys.argv[3]}.pkl')
print('hybrid', len(O))
