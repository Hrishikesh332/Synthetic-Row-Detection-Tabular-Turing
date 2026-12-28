"""T08: a hidden whole number n (number of items behind a row) ties f02, f04, f03, f07 and f09 together: f02 = a sum with c items that carry a huge negative placeholder (f02 = M2 - S2 c + a tiny rest), f04 = the mean of the same kind = M4 - S4 c/n + a tiny rest,
f03 = a/n and f07 = b/n rounded to 3 decimals, n lies close to 0.9 f09; the tiny rest of f02 follows f13, f09 and f12.  With c >= 1 the pair (f02, f04) gives n exactly.  All released real rows obey (100 %).
feats(R, D) -> DataFrame, one row per row of D.  Fitted on R only: p(n), p(n | f09), the spread of the tiny rests, the density of f04; steps and zeros are constants of the released real rows.
  a8_all   log evidence of everything; a8_24 (f02, f04), a8_249 with f09, a8_243 with f03, a8_247 with f07, a8_37 (f03, f07 same n), a8_39, a8_79, a8_379 with f09, a8_e the rest of f02 against f13, f09, f12
  a8_3, a8_7, a8_4  one column alone: is the value a fraction with a usual n (copied values are, smooth ones not); a8_c2 rest of f02 in the possible range; a8_n, a8_dn the n of (f02, f04) and its distance from f09"""

import numpy as np, pandas as pd

M4, S4, M2, S2 = 0.7730756, 21.2926190, 0.5569919, 0.2135246
Z = {
    'f03': (-1.5563481, 0.006090437),
    'f07': (-1.0674537, 0.00481883),
    'f09': (-1.150587, 0.016736893),
    'f10': (-1.1013113, 0.010664292),
    'f12': (-1.5287258, 0.003950625),
    'f13': (-1.2661437, 0.00179645),
}
NM = 700
N = np.arange(5, NM + 1).astype(float)
FLOOR = np.exp(-8.0)


def decode(D):
    d = {c: np.rint((D[c].values.astype(float) - a) / u) for c, (a, u) in Z.items()}
    d['f03'] /= 1000
    d['f07'] /= 1000
    f2 = D.f02.values.astype(float)
    d['f04'] = D.f04.values.astype(float)
    d['c'] = np.maximum(np.rint((M2 - f2) / S2), 0)
    d['e'] = (f2 - M2 + S2 * d['c']) * 1e6
    return d


def nhat(d):
    return np.where(d['c'] > 0, d['c'] * S4 / np.maximum(M4 - d['f04'], 1e-9), np.nan)


class Hist:
    """smoothed density of a small sample on a fixed grid"""

    def __init__(s, x, lo, hi, w, sm, fl):
        b = int(round((hi - lo) / w))
        h = np.histogram(np.clip(x, lo + w / 2, hi - w / 2), b, (lo, hi))[0].astype(float)
        k = np.exp(-0.5 * (np.arange(-4 * sm, 4 * sm + 1) / sm) ** 2)
        h = np.convolve(h, k / k.sum(), 'same')
        s.h = (1 - fl) * h / h.sum() / w + fl / (hi - lo)
        s.lo, s.w, s.b = lo, w, b

    def __call__(s, x):
        i = np.floor((x - s.lo) / s.w).astype(int)
        return np.where((i >= 0) & (i < s.b), s.h[np.clip(i, 0, s.b - 1)], 0.0)


def fit(R):
    d = decode(R)
    n = nhat(d)
    ok = (d['c'] > 0) & (n < 1500) & (n > 4)
    k = np.rint(n)
    r4 = (d['f04'] - M4)[d['c'] == 0]
    q = ok & (k <= 70)
    r4 = np.r_[r4, (d['f04'] - (M4 - S4 * d['c'] / np.maximum(k, 1)))[q]]
    W = {'h': Hist(r4, -4e-4, 6e-4, 5e-6, 2, 0.02)}
    y = np.log(np.maximum(M4 - d['f04'][d['c'] > 0], 1e-3))
    W['p0'] = (d['c'] == 0).mean()
    W['g'] = Hist(y, -7, 5, 0.05, 3, 0.02)
    x = d['f09'][ok]
    b = np.polyfit(x, n[ok], 1)
    for _ in range(20):
        r = n[ok] - np.polyval(b, x)
        w = 1 / np.sqrt(1 + (r / (2 * np.median(np.abs(r)))) ** 2)
        b = np.polyfit(x, n[ok], 1, w=w)
    W['b'] = b
    W['x'] = np.log(x + 10)
    W['r'] = np.rint(k[ok] - np.rint(np.polyval(b, x))).astype(int)
    ln = np.log(k[ok])
    lg = np.log(N)
    p = np.zeros(len(N))
    for a in ln:
        p += np.exp(-0.5 * ((lg - a) / 0.12) ** 2) / N
    W['pn'] = p / p.sum()
    A = np.column_stack([np.ones(len(R)), d['f13'], d['f09'], d['f12'], d['f10']])
    g = (d['e'] > -40) & (d['e'] < 140)
    w = np.ones(len(R)) * g
    for _ in range(40):
        c = np.linalg.lstsq(A * w[:, None], d['e'] * w, rcond=None)[0]
        r = d['e'] - A @ c
        w = g / np.sqrt(1 + (r / (2 * np.median(np.abs(r[g])))) ** 2)
    W['c'] = c
    sc = 0.6 + 0.02 * np.abs(A @ c)
    W['he'] = Hist((r / sc)[g], -30, 30, 0.25, 2, 0.03)
    W['me'] = Hist(d['e'][g], -40, 140, 1, 2, 0.03)
    return W


def prior9(W, x):
    """p(n | f09) for the values x of f09: rows x N"""
    u, ix = np.unique(x, return_inverse=True)
    dl = np.arange(-60, 61)
    P = np.zeros((len(u), len(N)))
    for i, a in enumerate(u):
        s = 0.06
        w = np.exp(-0.5 * ((W['x'] - np.log(max(a, 0) + 10)) / s) ** 2) + 1e-9
        h = np.bincount(np.clip(W['r'], -60, 60) + 60, w, 121)
        h = h / h.sum()
        h = np.convolve(h, [0.08, 0.2, 0.44, 0.2, 0.08], 'same')
        h = 0.985 * h + 0.015 * np.exp(-np.abs(dl) / 12.0) / np.exp(-np.abs(dl) / 12.0).sum()
        m = int(np.rint(np.polyval(W['b'], a))) + dl
        q = (m >= N[0]) & (m <= N[-1])
        P[i, (m[q] - int(N[0]))] = h[q]
    return P[ix]


def frac(v, n):
    x = v[:, None] * n[None]
    e = n[None] * 0.5e-3
    ok = (np.abs(x - np.rint(x)) <= e * 1.03 + 1e-6) / np.minimum(1, 2 * e)
    ok[v == 0] = 1.0
    return ok


def feats(R, D):
    W = fit(R)
    d = decode(D)
    m = len(D)
    out = {k: np.zeros(m) for k in ('24', '249', '243', '247', '37', '39', '79', '379', '3', '7', 'all', '4')}
    pn = W['pn'][None]
    y = np.log(np.maximum(M4 - d['f04'], 1e-3))
    far = M4 - d['f04'] > 6e-4
    g0 = np.where(
        far,
        (1 - W['p0']) * W['g'](y) / np.maximum(M4 - d['f04'], 1e-3),
        W['p0'] * W['h'](d['f04'] - M4) + 1e-3 * (1 - W['p0']),
    )
    g0 = np.maximum(g0, 1e-3)
    cc = np.arange(1, 31).astype(float)
    pc = np.bincount(np.clip(decode(R)['c'], 0, 31).astype(int), minlength=32)[1:31] + 0.3
    pc = pc / pc.sum() * (1 - W['p0'])
    lg = lambda v: np.log(np.maximum(v, FLOOR))
    for i in range(0, m, 1000):
        s = slice(i, i + 1000)
        c = d['c'][s][:, None]
        f4 = d['f04'][s][:, None]
        A = np.where(c > 0, W['h'](f4 - (M4 - S4 * c / N[None])), W['h'](f4 - M4)) / g0[s][:, None]
        T = frac(d['f03'][s], N)
        S = frac(d['f07'][s], N)
        P9 = prior9(W, d['f09'][s])
        o = {
            '24': (pn * A).sum(1),
            '249': (P9 * A).sum(1),
            '243': (pn * A * T).sum(1),
            '247': (pn * A * S).sum(1),
            '37': (pn * T * S).sum(1),
            '39': (P9 * T).sum(1),
            '79': (P9 * S).sum(1),
            '379': (P9 * T * S).sum(1),
            '3': (pn * T).sum(1),
            '7': (pn * S).sum(1),
            'all': (P9 * A * T * S).sum(1),
        }
        q = np.zeros(len(f4))
        for a, p in zip(cc, pc):
            q += p * (pn * W['h'](f4 - (M4 - S4 * a / N[None]))).sum(1)
        o['4'] = (q + W['p0'] * W['h'](f4[:, 0] - M4)) / g0[s]
        for k, v in o.items():
            out[k][s] = lg(v)
    A = np.column_stack([np.ones(m), d['f13'], d['f09'], d['f12'], d['f10']])
    pr = A @ W['c']
    sc = 0.6 + 0.02 * np.abs(pr)
    good = (d['e'] > -40) & (d['e'] < 140)
    e = np.where(
        good, lg(np.maximum(W['he']((d['e'] - pr) / sc) / sc, 1e-6) / np.maximum(W['me'](d['e']), 1e-6)), -8.0
    )
    nh = nhat(d)
    f = {'a8_all': out['all'] + np.clip(e, -6, 6)}
    f.update({'a8_' + k: v for k, v in out.items() if k != 'all'})
    f['a8_e'] = e
    f['a8_c2'] = np.clip(d['e'], -60, 200) / 50
    k = np.rint(np.nan_to_num(nh, nan=0))
    f['a8_n'] = np.log1p(np.minimum(k, 2000))
    f['a8_dn'] = np.where(
        d['c'] > 0,
        np.clip((k - np.polyval(W['b'], d['f09'])) / np.sqrt(np.maximum(d['f09'], 0) + 10), -6, 6),
        0,
    )
    from donor import donor, near

    O = []
    n9 = np.maximum(np.polyval(W['b'], d['f09']), 5.0)
    nq = np.where(d['c'] > 0, np.clip(np.nan_to_num(nh, nan=5.0), 5, 5000), n9)
    for i in range(0, m, 1000):
        s = slice(i, i + 1000)
        ok = {
            '3': (frac(d['f03'][s], N) > 0) & (d['f03'][s] > 0)[:, None],
            '7': (frac(d['f07'][s], N) > 0) & (d['f07'][s] > 0)[:, None],
        }
        g = donor(ok, n9[s], N, 'a8c_')
        g['a8c_e3'], g['a8c_e7'] = np.abs(near(ok['3'], nq[s], N)), np.abs(near(ok['7'], nq[s], N))
        O.append(pd.DataFrame(g))
    f.update({k: v.values for k, v in pd.concat(O, ignore_index=True).items()})
    f['a8c_24'] = np.where(d['c'] > 0, np.clip(np.log(nq / n9), -3, 3), 0.0)
    return pd.DataFrame(f).astype(np.float32)
