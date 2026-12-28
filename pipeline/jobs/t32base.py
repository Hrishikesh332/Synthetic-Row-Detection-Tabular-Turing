"""base posterior for the tree corrections (tilt.py) after the prior corrections (tiltp.py) of the named tables: python out/t32base.py RUN PRIORTAG TABLES OUT     -> out/build21_h24{OUT}.pkl"""

import sys

a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
from common_i import *

H = dict(pd.read_pickle(f'out/build21_h24{a[0]}.pkl'))
for t in a[2].split(','):
    ix, L = H[t][0], np.asarray(H[t][1], float).copy()
    z = pd.read_pickle(f'out/tilt/{a[1]}_{t}.pkl')
    src = ix.get_level_values(0).values.astype(str)
    rid = ix.get_level_values(1).values
    for g, o in z['o'].items():
        m = dict(zip([tuple(k) for k in z['key']], o['r']))
        L[:, g] += np.array([m.get((s, r), 0.0) for s, r in zip(src, rid)]) - np.log(
            np.mean(np.exp(o['r0'].clip(-20, 20)))
        )
    H[t] = (ix, L, *H[t][2:])
pd.to_pickle(H, f'out/build21_h24{a[3]}.pkl')
print('ok', a[2])
