"""blend and calibration helpers of loc.py without its command line"""

from build21 import *
from scipy.optimize import minimize

EPS = 0.03
g6 = CL.index('G6b')
KEEP = [i for i, c in enumerate(CL) if c != 'G6b']


def mix(O, sp, k):
    Q = 0
    n = 0
    src = None
    for a in sp.split(','):
        g, w = a.split('=')
        s, bl, P = O[g][k]
        s = np.asarray(s).astype(str)
        assert src is None or (len(s) == len(src) and (s == src).all()), (sp, k)
        src = s
        P = np.maximum(P.astype(float), 1e-5)
        Q = Q + float(w) * np.log(P / P.sum(1, keepdims=True))
        n += float(w)
    Q = Q / n
    C = np.column_stack([np.logaddexp(Q[:, i], Q[:, g6]) if CL[i] == 'G6' else Q[:, i] for i in KEEP])
    return (
        src,
        C - np.logaddexp.reduce(C, 1)[:, None],
        np.exp(Q[:, g6] - np.logaddexp(Q[:, g6], Q[:, CL.index('G6')])),
    )


def wau(s, wp, wn):
    return wauc(s, wp, wn)


def calfit(C, y, w):
    def f(p):
        Z = C * np.exp(p[0]) + np.r_[0, p[1:]]
        Z = Z - np.logaddexp.reduce(Z, 1)[:, None]
        return -(w * Z[np.arange(len(y)), y]).sum() + 0.002 * (p**2).sum()

    p = minimize(f, np.zeros(10), method='L-BFGS-B').x
    return lambda A: A * np.exp(p[0]) + np.r_[0, p[1:]]
