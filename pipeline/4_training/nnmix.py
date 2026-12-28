"""mean of several plain-value networks per table (log probabilities, weights renormalised over the folders that have the table):   python nnmix.py out/rawnn_mix out/rawnn:.6 out/rawnn_v2:.4 .."""

import sys, os, glob, numpy as np, pandas as pd

O = sys.argv[1]
P = [(a.rsplit(':', 1)[0], float(a.rsplit(':', 1)[1])) for a in sys.argv[2:]]
os.makedirs(O, exist_ok=True)
o = []
for t in sorted({os.path.basename(f)[:-4] for d, _ in P for f in glob.glob(f'{d}/T*.pkl')}):
    if os.environ.get('TABS') and t not in os.environ['TABS'].split(','):
        continue
    Q = [(pd.read_pickle(f'{d}/{t}.pkl'), w) for d, w in P if os.path.exists(f'{d}/{t}.pkl')]
    R = dict(Q[0][0])
    assert all((np.asarray(q['rid']).astype(str) == np.asarray(R['rid']).astype(str)).all() for q, _ in Q)
    s = sum(w for _, w in Q)
    L = sum(q['L'].astype(float) * w for q, w in Q) / s
    R['L'] = (L - np.logaddexp.reduce(L, 1)[:, None]).astype(np.float32)
    pd.to_pickle(R, f'{O}/{t}.pkl')
    o.append(f'{t}:{len(Q)}')
print('mixed', len(o), ' '.join(o))
