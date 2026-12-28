"""plain-value networks trained on the old copies of generators 1, 4 and 6: the same corrections as for the finished posterior (tiltfin.py, TPARTS=1+4+6).   python fixnn.py IN OUT [TABLES]      env W1, W4, W4F, W6"""

import sys, os

a = sys.argv[1:]
os.environ['TPARTS'] = '1+4+6'
sys.argv = ['x']
from tiltfin import *

I, O = a[:2]
os.makedirs(O, exist_ok=True)
n = 0
for f in sorted(os.listdir(I)):
    t = f[:-4]
    if not f.endswith('.pkl') or f[0] != 'T' or (len(a) > 2 and t not in a[2].split(',')):
        continue
    z = dict(pd.read_pickle(f'{I}/{f}'))
    nT = int(z['nT'])
    ix = pd.MultiIndex.from_arrays(
        [np.r_[np.repeat('test', nT), np.repeat('L', len(z['rid']) - nT)], np.asarray(z['rid']).astype(str)]
    )
    C, ok = corr(t, ix)
    L = np.asarray(z['L'], float) + C[:, 1:]
    z['L'] = (L - np.logaddexp.reduce(L, 1)[:, None]).astype(np.float32)
    pd.to_pickle(z, f'{O}/{f}')
    n += 1
print('corrected', n, 'tables', I, '->', O)
