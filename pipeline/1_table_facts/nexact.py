"""Exact number of rows the z-score scaler was fitted on: raw values are whole numbers m of a decimal step, z = s*m - s*M/n with M = sum of m over the n fitted rows, so -a/s is a fraction with denominator n and n^2/s^2 (or n(n-1)/s^2) is a whole number.
python nexact.py [TABLES]"""

import sys
from common_i import *
from tabturing.copies.grids import table_grids


def fine(x, a, s):
    """least squares grid from a first guess, robust; returns a, s, sd of a at the centre, relative sd of s, residual sd, share on grid"""
    for _ in range(4):
        m = np.round((x - a) / s)
        r = x - a - s * m
        ok = np.abs(r) < 2e-6 * (1 + 0 * np.abs(x))
        if ok.sum() < 30 or len(np.unique(m[ok])) < 4:
            return None
        mc = m[ok].mean()
        q = ((m[ok] - mc) ** 2).sum()
        s2 = ((m[ok] - mc) * (x[ok] - x[ok].mean())).sum() / q
        a2 = x[ok].mean() - s2 * mc
        s, a = s2, a2
    r = x[ok] - a - s * m[ok]
    return a, s, 2.9e-7 / np.sqrt(ok.sum()), 2.9e-7 / np.sqrt(q), r.std(), ok.mean(), mc


def cands(t):
    tr, te, F, num, cat = load(t)
    R = pd.concat([tr[tr.label == 'real'][F], te[F]], ignore_index=True)
    G = table_grids(t)
    out = []
    for c in num:
        g = G.get(c) if isinstance(G, dict) else None
        x = R[c].dropna().values.astype(float)
        miss = 1 - len(x) / len(R)
        if g is None:
            continue
        o = fine(x, float(g[0]), float(g[1]))
        if o is None:
            continue
        a, s, ea, es, rs, sh, mc = o
        f = -a / s
        err = np.sqrt((ea / s) ** 2 + ((f - mc) * es / s) ** 2)
        out.append((c, s, f, err, es / s, rs, sh, miss))
    return out


if __name__ == '__main__':
    T = sys.argv[1].split(',') if len(sys.argv) > 1 else TABLES
    for t in T:
        C = cands(t)
        nr = (load(t)[0].label == 'real').sum()
        N = np.arange(60, 40001)
        LL = np.zeros(len(N))
        L2 = np.zeros(len(N))
        L3 = np.zeros(len(N))
        use = 0
        txt = []
        for c, s, f, err, es, rs, sh, miss in C:
            if miss > 0 or sh < 0.7:
                continue
            e = np.sqrt(err**2 + 1e-18)
            d = np.abs(N * f - np.round(N * f)) / N
            sd = e
            p = np.exp(-0.5 * (d / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            base = N * 1.0
            l = np.log(0.98 * p / base + 0.02)
            LL += l
            use += 1
            for L, K in ((L2, N.astype(float) ** 2 / s**2), (L3, N.astype(float) * (N - 1) / s**2)):
                eK = 2 * es * K
                w = eK < 0.15
                dd = np.abs(K - np.round(K))
                L += np.where(
                    w,
                    np.log(
                        0.98
                        * np.exp(-0.5 * (dd / np.maximum(eK, 1e-3)) ** 2)
                        / (np.maximum(eK, 1e-3) * 2.507)
                        + 0.02
                    ),
                    0,
                )
            txt.append(f'{c}:s={s:.3g},err={err:.1g}')
        if not use:
            print(t, 'no column')
            continue
        o = np.argsort(-LL)[:5]
        print(
            t,
            'n_real',
            nr,
            'columns',
            use,
            '| n:',
            ' '.join(f'{N[i]}({LL[i]:.1f};{L2[i]:.1f};{L3[i]:.1f})' for i in o),
            '| n/n_real %.3f' % (N[o[0]] / nr),
            '|',
            ' '.join(txt[:4]),
            flush=True,
        )
