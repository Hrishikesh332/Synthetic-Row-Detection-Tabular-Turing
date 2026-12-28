"""detection trees of dtree.py put into the detection posterior of an assembled run: the log likelihood of the class 'real' is moved so that the log odds synthetic : real are DTW * trees + (1 - DTW) * run (run brought to the level and the spread of the trees).
The log odds of the trees are calibrated first (out/dtcal.pkl: intercept and slope from released rows that no model had seen, out/dtcal.py), so the number of synthetic rows that compo3.py finds afterwards is not biased.
python adddt.py NAME COMPO      changes out/build21_{NAME}.pkl      env DTR folder (out/dtr), DTW share of the trees (.8), DTT tables (default all with a file)"""

import os, sys
from common_i import *
from addraw import al

D_, W_, TT = (
    os.environ.get('DTR', 'out/dtr'),
    float(os.environ.get('DTW', '.8')),
    [x for x in os.environ.get('DTT', '').split(',') if x],
)
f = f'out/build21_{sys.argv[1]}.pkl'
A = dict(pd.read_pickle(f))
K = pd.read_pickle(f'out/compo3_{sys.argv[2]}.pkl')
o = []
CAL = pd.read_pickle('out/dtcal.pkl')
WT = dict((x.split(':')[0], float(x.split(':')[1])) for x in os.environ.get('DTWT', '').split(',') if x)
for t in list(A):
    if not os.path.exists(f'{D_}/{t}.pkl') or (TT and t not in TT):
        continue
    ix, L = A[t][0], np.asarray(A[t][1], float).copy()
    R = pd.read_pickle(f'{D_}/{t}.pkl')
    q = al(R, t, ix)
    assert (q >= 0).all(), t
    v0, v1 = CAL.get(t, (np.mean([v[0] for v in CAL.values()]), np.mean([v[1] for v in CAL.values()])))
    new = v0 + v1 * R['D'].mean(1)[q]
    pr = np.maximum(np.asarray(K[t]['pres'], float), 0.02)
    old = np.log((np.exp((L[:, 1:] - L[:, :1]).clip(-40, 40)) * pr).sum(1))
    k = ix.get_level_values(0).values == 'test'
    a = WT.get(t, W_)
    c = new[k].std() / old[k].std()
    S = a * new + (1 - a) * (new[k].mean() + (old - old[k].mean()) * c) + np.log(pr.sum())
    L[:, 0] += old - S
    A[t] = (ix, L, *A[t][2:])
    o.append(
        f'{t} (spread {old[k].std():.2f} -> {S[k].std():.2f}, level {old[k].mean()-np.log(pr.sum()):.2f} -> {S[k].mean()-np.log(pr.sum()):.2f})'
    )
os.path.islink(f) and os.unlink(f)
pd.to_pickle(A, f)
print('detection trees in', len(o), 'tables:', ' '.join(o))
