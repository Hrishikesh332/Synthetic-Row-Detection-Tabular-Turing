"""plain-value networks of the final file: mixture of training lengths and share per table chosen by out/nnopt.py
python out/mkn3.py WEIGHTS.pkl|json START OUT SETTING     START = folder used where nothing was changed, OUT = new folder, SETTING = text file with the line N3T=.. for the settings file"""

import sys, os, json, pickle
import numpy as np, pandas as pd

W, ST, OUT, SET = sys.argv[1:5]
D = json.load(open(W)) if W.endswith('.json') else pd.read_pickle(W)
os.makedirs(OUT, exist_ok=True)
nm = lambda B: B - np.logaddexp.reduce(B, 1)[:, None]
N = []
for i in range(1, 39):
    t = 'T%02d' % i
    f = f'{ST}/{t}.pkl'
    if not os.path.exists(f):
        continue
    R = pd.read_pickle(f)
    w = {k: v for k, v in D.get(t, {}).items() if k != '_share' and v >= 0.03}
    if w:
        L = 0
        s = sum(w.values())
        key = np.asarray(R['rid']).astype(str)
        nT = R['nT']
        k0 = pd.MultiIndex.from_arrays([np.r_[np.repeat('test', nT), np.repeat('L', len(key) - nT)], key])
        for d, v in w.items():
            r = pd.read_pickle(f'out/{d}/{t}.pkl')
            q = np.asarray(r['rid']).astype(str)
            k1 = pd.MultiIndex.from_arrays(
                [np.r_[np.repeat('test', r['nT']), np.repeat('L', len(q) - r['nT'])], q]
            )
            j = k1.get_indexer(k0)
            assert (j >= 0).all()
            L = L + v / s * nm(np.asarray(r['L'], float)[j])
        R = dict(R)
        R['L'] = nm(L).astype(np.asarray(R['L']).dtype)
        x = D[t].get('_share')
        if x:
            N.append(f'{t}={round(1.03*(1-x),4):g}:0:{round(1.03*x,4):g}')
    pickle.dump(R, open(f'{OUT}/{t}.pkl', 'wb'))
if not W.endswith('.json'):
    json.dump(D, open(SET + '.json', 'w'), indent=0, sort_keys=True)
open(SET, 'w').write('N3X=' + ','.join(N) + '\n')
print('tables with an own mixture', len(D), '| own shares', ','.join(N))
