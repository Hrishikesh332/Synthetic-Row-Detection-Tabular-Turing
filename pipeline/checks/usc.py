"""label-free score of out/ucmp.py with the confidence of every model taken out: a scale per table (log-normal prior around the common best scale, width .25), no offsets; all = nine generators, pres = only the present ones
python out/usc.py COMPO DETRUN NAME=SPEC ..    SPEC as in out/cms.py (run, folder, @tag, mixtures a:w+b)    env TABS, PT, SKIPM=1 leaves out models that a table does not have"""

import sys, os

sys.path.insert(0, '.')
sys.path.insert(0, 'out')
a = sys.argv[1:]
sys.argv = ['x']
from cms import *
from joblib import Parallel, delayed

CO, DR = a[:2]
SRC = [x.split('=', 1) for x in a[2:]]
SC = np.exp(np.arange(-1.2, 1.21, 0.1))
T = os.environ['TABS'].split(',') if os.environ.get('TABS') else ['T%02d' % i for i in range(1, 39)]
K = pd.read_pickle(f'out/compo3_{CO}.pkl')


def one(t):
    b = base(CO, DR, [t])[t]
    w = b['w']
    k = w > 0.01
    n = np.asarray(K[t]['n'], float)
    q = b['q']
    lc = np.log(9 * n / n.sum() + 1e-9)
    lp = np.where(q, np.log(q.sum() * np.where(q, n, 0) / max(n[q].sum(), 1) + 1e-9), -60.0)
    o = {}
    for nme, s in SRC:
        m = model(s, t, b['ids'])
        if m is None:
            o[nme] = None
            continue
        m = m[: b['nT']][k]
        A = np.zeros((2, len(SC), k.sum()), np.float32)
        for i, c in enumerate(SC):
            L = nm(c * m)
            A[0, i] = w[k] * np.logaddexp.reduce(L + lc, 1)
            A[1, i] = w[k] * (
                np.logaddexp.reduce(L + lp, 1) - np.logaddexp.reduce(L + np.where(q, 0, -60.0), 1)
            )
        o[nme] = A
    return t, o


R = dict(Parallel(int(os.environ.get('W', 6)))(delayed(one)(t) for t in T))
ok = [t for t in T if all(R[t][n] is not None for n, _ in SRC)]
print(
    len(ok),
    'tables',
    ' '.join(t for t in T if t not in ok) and 'without ' + ' '.join(t for t in T if t not in ok),
)


def fit(n, v):
    S = np.array([R[t][n][v].sum(1) for t in ok])
    g = S.sum(0).argmax()
    pen = ((np.log(SC) - np.log(SC[g])) ** 2) / 2 / 0.25**2
    return SC[g], {t: int((S[i] - pen).argmax()) for i, t in enumerate(ok)}


for v, nn in ((0, 'all'), (1, 'pres')):
    F = {n: fit(n, v) for n, _ in SRC}
    n0 = SRC[0][0]
    r0 = {t: R[t][n0][v][F[n0][1][t]] for t in ok}
    b0 = sum(x.sum() for x in r0.values())
    for n, _ in SRC:
        d = np.concatenate([R[t][n][v][F[n][1][t]] - r0[t] for t in ok])
        one_ = sum(R[t][n][v][12].sum() for t in ok)
        print(
            f'{nn:4s} {n:12s} scale 1 {one_:7.1f} | common scale {F[n][0]:.2f} | own scales {b0+d.sum():7.1f}  against the first {d.sum():+7.1f} ± {(d**2).sum()**.5:.1f}'
        )
    if os.environ.get('PT'):
        print(
            pd.DataFrame({n: {t: (R[t][n][v][F[n][1][t]] - r0[t]).sum() for t in ok} for n, _ in SRC})
            .T.round(1)
            .to_string()
        )
