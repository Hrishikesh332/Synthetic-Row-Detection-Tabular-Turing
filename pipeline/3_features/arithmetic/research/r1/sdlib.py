from lib import *

SD = {'T36': dict(n='f10', s='f01', dec=2), 'T23': dict(n='f04', s='f10', dec=3)}


def grids(t):
    from pickle import load as _l

    R = load(t)[0]
    R = R[R.label == 'real']
    d = SD[t]
    u = np.sort(R[d['n']].unique())
    stepn = np.median(np.diff(u)[:8])
    v = np.sort(R[d['s']].unique())
    dv = np.diff(v)
    h0 = dv[dv > 1e-6].min()
    for lim in (60, 200, 700, 2500, 8000, 30000, 10**7):
        for _ in range(3):
            k = np.round((v - v[0]) / h0)
            m = (k > 0) & (k <= lim)
            h0 = ((v - v[0])[m] * k[m]).sum() / (k[m] ** 2).sum()
    k = np.round((v - v[0]) / h0)
    return u[0], stepn, v[0], h0, np.abs((v - v[0]) / h0 - k).max()


def decode(t, D, g=None):
    d = SD[t]
    g = g or grids(t)
    n = np.rint((D[d['n']].values - g[0]) / g[1]).astype(int)
    s = np.rint((D[d['s']].values - g[2]) / g[3]).astype(int)
    return n, s


_A = {}


def attain(n, dec, smax):
    """boolean table over s = 0..smax (units of the last decimal): is s the rounded standard deviation (ddof 1) of n whole numbers?"""
    if (n, dec, smax) in _A:
        return _A[n, dec, smax]
    ok = np.zeros(smax + 1, bool)
    ok[0] = True
    if n == 2:
        m = np.arange(0, int(smax / 10**dec * 1.5) + 3)
        v = np.rint(m / np.sqrt(2) * 10**dec).astype(int)
        ok[v[v <= smax]] = True
    elif n >= 3:
        qmax = int(n * (n - 1) * (smax / 10**dec + 1) ** 2) + 2
        if n <= 4:
            lim = int(np.sqrt(2 * n) * (smax / 10**dec)) + 3
            lim = min(lim, 400 if n == 3 else 160)
            a = np.arange(lim + 1)
            if n == 3:
                x, y = np.meshgrid(a, a)
                Q = 3 * (x**2 + y**2) - (x + y) ** 2
                Q = np.unique(Q)
            else:
                Q = set()
                for z in range(lim + 1):
                    x, y = np.meshgrid(a[z:], a[z:])
                    q = 4 * (x**2 + y**2 + z * z) - (x + y + z) ** 2
                    Q.update(np.unique(q[q <= qmax]).tolist())
                Q = np.array(sorted(Q))
        else:
            q = np.arange(qmax + 1)
            r = np.arange(n)
            cl = np.unique((n * r - r * r) % (2 * n))
            Q = q[np.isin(q % (2 * n), cl)]
        v = np.rint(np.sqrt(Q / (n * (n - 1))) * 10**dec).astype(int)
        ok[v[v <= smax]] = True
    _A[n, dec, smax] = ok
    return ok


def compat(n, s, dec, off=0, width=None):
    """compatibility of (n+off, s) and the share of compatible values in a window around s (chance level)"""
    c = np.zeros(len(n), bool)
    p = np.ones(len(n))
    smax = int(s.max() * 1.1) + 500
    for m in np.unique(n + off):
        i = np.where(n + off == m)[0]
        if m < 2:
            c[i] = False
            p[i] = np.nan
            continue
        ok = attain(int(m), dec, smax)
        cs = np.r_[0, np.cumsum(ok)]
        w = np.maximum((s[i] * 0.15).astype(int), 10**dec // 4)
        lo = np.maximum(s[i] - w, 0)
        hi = np.minimum(s[i] + w, smax)
        c[i] = ok[s[i]]
        p[i] = (cs[hi + 1] - cs[lo]) / (hi + 1 - lo)
    return c, p
