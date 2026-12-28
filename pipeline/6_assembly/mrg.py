"""Complete run = run BASE with the tables TABLES taken from the partial assembly NEW (asm24.sh fills all other tables of a partial assembly with the OLD models of p22, so they must never be taken over).   python mrg.py NEW BASE TABLES OUT   -> out/build21_{d24,a24}{OUT}.pkl"""

import sys
import common_i, pandas as pd

N, B, T, O = sys.argv[1:5]
T = T.split(',')
assert O not in (N, B)
for x in ('d24', 'a24'):
    A = dict(pd.read_pickle(f'out/build21_{x}{B}.pkl'))
    C = pd.read_pickle(f'out/build21_{x}{N}.pkl')
    A.update({t: C[t] for t in T})
    pd.to_pickle(A, f'out/build21_{x}{O}.pkl')
    print(x, 'taken from', N, len(T), 'complete', len(A))
