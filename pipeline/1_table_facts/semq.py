"""Purity and coverage of the likely-real rows for several selection rules, from the current posterior.  python semq.py [RUN]"""

import sys
from common_i import *
from semi import sem_mask

O = pd.read_pickle(f"out/build21_{sys.argv[1] if len(sys.argv)>1 else 'w2'}.pkl")
C = pd.read_pickle('out/compo3_w2.pkl')
r = []
tot = {}
for t in TABLES:
    te = pd.read_csv(ROOT / f'test/{t}.csv')
    ix, L = O[t][:2]
    W = pd.DataFrame(L, index=ix).loc['test'].reindex(te.row_id.values).values + np.log(
        np.r_[len(te) - C[t]['S'], np.maximum(C[t]['n'], 0.02)]
    )
    W = np.exp(W - np.logaddexp.reduce(W, 1)[:, None])
    p = W[:, 0]
    s = np.mean([sem_mask(t, k) for k in range(4)], 0)
    q = dict(t=t, n=len(te))
    for nm, m in [('now', s), ('draw', p)] + [(f'>{x}', (p > x) * 1.0) for x in (0.5, 0.7, 0.8, 0.9, 0.95)]:
        a, b, c, d = (m * (1 - p)).sum(), m.sum(), (m * p).sum(), (1 - p).sum()
        q[nm] = f'{a/b:.3f}/{c/p.sum():.2f}'
        e = tot.setdefault(nm, np.zeros(4))
        e += [a, b, c, d]
    r.append(q)
print('share of synthetic rows among the selected / share of the real rows selected')
print(pd.DataFrame(r).to_string(index=False))
P = sum(len(pd.read_csv(ROOT / f'test/{t}.csv')) for t in TABLES)
for k, v in tot.items():
    print(
        k,
        'synthetic share %.3f, real rows covered %.3f, share of all synthetic rows that get in %.3f'
        % (v[0] / v[1], v[2] / (P - v[3]), v[0] / v[3]),
    )
