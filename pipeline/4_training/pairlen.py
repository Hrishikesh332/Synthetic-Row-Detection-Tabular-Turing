"""own training length of the plain-value network inside the pair of generators 1 and 4: the finished mixture stays, only the network behind the pair changes; label-free score (.5*all + pres) against the present one per table
python out/pairlen.py COMPO DETRUN MAINRUN FOLDER_NOW FOLDER,FOLDER,..     env as out/nnsel.py"""

import sys, os

A = sys.argv[1:]
CO_, DR_, MN_, NOW, FL = A[:5]
sys.path.insert(0, '.')
sys.path.insert(0, 'out')
FL = FL.split(',')
sys.argv = ['x', CO_, DR_, MN_, '']
src = open('out/nnsel.py').read().split('for t in TB:')[0]
exec(src.split('"""', 2)[2], globals())
from joblib import Parallel, delayed

_mix = mix


def job(t):
    if not os.path.exists(f'out/{NOW}/{t}.pkl'):
        return t, {}
    b = base(CO, DR, [t])[t]
    if not (b['q'][0] and b['q'][3]):
        return t, {}
    M = model(MN, t, b['ids'])
    z = zpair(t, b['ids'])
    s = S0(t)
    V = nm(model(NOW, t, b['ids']))
    o = {}

    def go(V4, W=None):
        c = W or (P2 if t in FEW else P1)
        B = nm(1.03 * ((1 - s) * M + s * V))
        p = (
            c[0] * (M[:, 0] - M[:, 3])
            + (c[1] * np.nan_to_num(z) if z is not None else 0)
            + c[2] * (V4[:, 0] - V4[:, 3])
        )
        m = np.logaddexp(B[:, 0], B[:, 3])
        B[:, 0] = m - np.logaddexp(0, -p)
        B[:, 3] = m - np.logaddexp(0, p)
        g = globals()
        g['mix'] = lambda *a, **k: B
        try:
            x, y, _ = sc(t, M, V, z, b, s)
        finally:
            g['mix'] = _mix
        return 0.5 * x + y

    r = go(V)
    for f in FL:
        if os.path.exists(f'out/{f}/{t}.pkl'):
            V4 = nm(model(f, t, b['ids']))
            e = go(V4) - r
            o[f] = (e.sum(), e.std() * len(e) ** 0.5)
            e = go(nm(0.5 * V + 0.5 * V4)) - r
            o[f + '/2'] = (e.sum(), e.std() * len(e) ** 0.5)
    return t, o


R = dict(Parallel(4)(delayed(job)(t) for t in ['T%02d' % i for i in range(1, 39)]))
X = pd.DataFrame({t: {k: v[0] for k, v in o.items()} for t, o in R.items() if o}).T
E = pd.DataFrame({t: {k: v[1] for k, v in o.items()} for t, o in R.items() if o}).T
X.columns = [c.replace('rawnn_', '') for c in X.columns]
E.columns = X.columns
print(X.round(1).to_string())
print('sum', X.sum().round(1).to_dict())
print('sd ', (E**2).sum().pow(0.5).round(1).to_dict())
