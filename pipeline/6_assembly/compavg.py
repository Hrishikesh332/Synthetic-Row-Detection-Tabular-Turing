"""Mean of several composition estimates (P(present), rows per generator, S).   python compavg.py OUT RUN1=w RUN2=w .."""

import sys
import numpy as np, pandas as pd

o = sys.argv[1]
C = [(pd.read_pickle(f'out/compo3_{a.split("=")[0]}.pkl'), float(a.split('=')[1])) for a in sys.argv[2:]]
W = sum(w for _, w in C)
O = {}
for t in C[0][0]:
    d = dict(C[-1][0][t])
    for k in ('S', 'pres', 'n'):
        d[k] = sum(w * np.asarray(c[t][k], float) for c, w in C) / W
    d['S'] = float(d['S'])
    O[t] = d
pd.to_pickle(O, f'out/compo3_{o}.pkl')
print(
    o,
    'tables',
    len(O),
    'pairs %.1f' % sum(O[t]['pres'].sum() for t in O),
    'rows %.0f' % sum(O[t]['S'] for t in O),
)
