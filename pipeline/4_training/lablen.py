"""AUC of single plain-value networks on the labelled rows by training length (thousandths against the first folder), means per generator and for the donor-based (1, 2, 5) and model-based generators.   python out/lablen.py COMPO DETRUN FIRST FOLDER .."""

import sys

sys.path.insert(0, '.')
sys.path.insert(0, 'out')
a = sys.argv[1:]
sys.argv = ['x']
from cms import *


def wauc(p, n, w):
    o = np.argsort(n, kind='mergesort')
    n, w = n[o], np.r_[0, np.cumsum(w[o])]
    return ((w[np.searchsorted(n, p, 'left')] + w[np.searchsorted(n, p, 'right')]) / 2).mean() / w[-1]


CO, DR = a[:2]
FL = a[2:]
K = pd.read_pickle(f'out/compo3_{CO}.pkl')
o = []
for t in ['T%02d' % i for i in range(1, 39)]:
    b = base(CO, DR, [t])[t]
    if not (b['lab'] != '').any():
        continue
    nT = b['nT']
    w = b['w']
    n = np.asarray(K[t]['n'], float)
    H = nm(getm(DR, t, b['ids'])[:nT] + np.log(n + 1e-6))
    r = {}
    for f in FL:
        L = getm(f, t, b['ids'])
        if L is None:
            continue
        for g in sorted(set(b['lab']) - {''}):
            h = int(g[1]) - 1
            y = n.copy()
            y[h] = 0
            X = L + np.log(np.maximum(y / y.sum(), 1e-3))[None]
            v = L[:, h] - np.logaddexp.reduce(np.delete(X, h, 1), 1)
            q = np.where(b['lab'] == g)[0]
            r.setdefault(g, {})[f] = wauc(v[q + nT], v[:nT], w * (1 - np.exp(H[:, h])))
    o += [(t, g, *[x.get(f, np.nan) for f in FL]) for g, x in r.items()]
D = pd.DataFrame(o, columns=['t', 'g'] + FL)
X = D.copy()
X[FL[1:]] = (1000 * (D[FL[1:]].sub(D[FL[0]], axis=0))).round(1)
X[FL[0]] = D[FL[0]].round(4)
print(X.to_string(index=False))
print('mean per generator')
print(X.groupby('g')[FL[1:]].agg(['mean', 'count']).round(1).to_string())
