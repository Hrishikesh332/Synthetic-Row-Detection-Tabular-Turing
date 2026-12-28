"""T34: the number columns are statistics of ONE hidden list of V events (year, whole number x >= 1): V = f02, N = sum x = f09, f15 = sample sd of x, f11 = skewness, f14 = excess kurtosis (both bias corrected),
f08 = number of different x, f03 = share of x >= 4, f04 = share k/V, f06 = % change of the mean x between the events before the median year and the others, f07 = mean gap (span in years / (V-1)), f12 = sample sd of the gaps, f01 = number of different years.
Every released real row obeys all of it.  feats(R, D) -> DataFrame, one row per row of D; fitted on R only: distribution of V, of the split point and of (span + 1 - years); grid steps and zeros are constants of the released real rows.
  a34_all   log evidence of all links with V = f02, N = f09        a34_f03 .. a34_f01 the same per link: log 1/chance if the link holds, -8 if it is impossible
  a34c_*   donor counts, see donor.py
  a34_h*    the same WITHOUT f02: is there any hidden V that explains the named columns together (f03, f04, f07 with f12, f09 with f15)  -> which columns still belong to one copied row (G2: a whole half; G1, G4: single columns)"""

import numpy as np, pandas as pd

G = {
    'f01': (-1.2244182873913367, 0.015977986003159843),
    'f02': (-0.2444718164456779, 0.00018290650525177836),
    'f03': (-0.5698320121322422, 6.570775072697425e-05),
    'f04': (-3.6285994359428253, 0.0012323853571623612),
    'f06': (-3.0137594557841347, 3.1052219846465455e-05),
    'f07': (-0.5381836229042352, 1.7000364086821113e-05),
    'f08': (-0.5399284625227445, 0.049230177623317176),
    'f09': (-0.22233360605965422, 4.468508408177805e-05),
    'f11': (-0.7744923454602649, 0.00017276583364479807),
    'f12': (-0.643480335562849, 0.0001155111609054109),
    'f14': (-0.05141460276123581, 7.683482326559403e-06),
    'f15': (-0.32463750457195356, 1.479853840078077e-05),
}
OFF = dict(f01=3, f02=6, f03=0, f04=0, f06=-95245, f07=21, f08=1, f09=6, f11=-374, f12=46, f14=-333, f15=0)
SC = dict(f03=1e5, f04=1e4, f06=1e5, f07=1e4, f11=1e3, f12=1e3, f14=1e2, f15=1e4)
BAD, VM = -8.0, 2000


def decode(D):
    return {
        c: (np.rint((D[c].values.astype(float) - a) / u) + OFF[c]) / SC.get(c, 1) for c, (a, u) in G.items()
    }


def fr(q, V, h):
    """q*V whole within the rounding h of q; chance"""
    x = q * V
    e = V * h
    return np.abs(x - np.rint(x)) <= e * 1.03 + 1e-7, np.minimum(1, 2 * e)


def sdq(s, V, N, h):
    """sum of squares of V whole numbers with sum N from their sample sd s: whole and as odd/even as N; returns ok, chance, the whole number"""
    q = s * s * (V - 1) + N * N / V
    e = 2 * s * (V - 1) * h + 1e-6
    t = (q - N) / 2
    r = np.rint(t)
    return np.abs(t - r) * 2 <= e * 1.03 + 1e-5, np.minimum(1, e), r * 2 + N, e


def ev(ok, p, cap=9.0):
    return np.where(ok, np.minimum(-np.log(np.maximum(p, 1e-6)), cap), BAD)


def links(d, W):
    V, N = d['f02'], d['f09']
    o = {}
    n = V
    sd = d['f15']
    k, p = fr(d['f03'], V, 0.5e-5)
    o['f03'] = np.where((d['f03'] == 0), 0, ev(k, p))
    k3 = np.rint(d['f03'] * V)
    k, p = fr(d['f04'], V, 0.5e-4)
    o['f04'] = np.where((d['f04'] == 0) & (V < 40), 1.0, ev(k, p))
    ok, p, Q, e = sdq(sd, V, N, 0.5e-4)
    b = np.floor(N / V)
    r = N - b * V
    lo = (V - r) * b * b + r * (b + 1) ** 2
    hi = (N - V + 1) ** 2 + (V - 1.0)
    ok &= (N >= V) & (Q >= lo - e - 1e-6) & (Q <= hi + e + 1e-6)
    z = sd == 0
    l = ev(ok, p)
    o['f15'] = np.where(z, np.where(N == V, 3.0, BAD), np.where(N == V, BAD, l))
    one = N == V
    m = N / V
    M2 = np.maximum(Q - V * m * m, 1e-9)
    sg = np.sqrt(n * (n - 1.0))
    g3 = sg / (n - 2.0) * 0 + (n - 2.0) / sg * n * (M2 / n) ** 1.5
    C3 = d['f11'] * g3 + 3 * m * Q - 2 * n * m**3
    e3 = 0.0005 * g3 + 1e-6
    t = (C3 - N) / 6
    r3 = np.rint(t)
    ok = (np.abs(t - r3) * 6 <= e3 * 1.03 + 1e-4) & (C3 * N >= Q * Q * (1 - 1e-9) - e3 * N - N)
    q = ev(ok, np.minimum(1, e3 / 3))
    q[(e >= 1) & ok] = 0
    o['f11'] = np.where(one, np.where(d['f11'] == 0, 2.0, BAD), np.where((d['f11'] == 0) & (sd == 0), BAD, q))
    C3 = r3 * 6 + N
    g2 = (d['f14'] * (n - 2) * (n - 3) / (n - 1) - 6) / (n + 1)
    M4 = (g2 + 3) * M2 * M2 / n
    C4 = M4 + 4 * m * C3 - 6 * m * m * Q + 3 * n * m**4
    e4 = 0.005 * (n - 2) * (n - 3) / (n - 1) / (n + 1) * M2 * M2 / n + 1e-5
    t = (C4 - Q) / 12
    ok = np.abs(t - np.rint(t)) * 12 <= e4 * 1.03 + 1e-3
    q = ev(ok, np.minimum(1, e4 / 6))
    q[((e >= 1) | (e3 >= 3))] = 0
    bad = (g2 + 3) < (d['f11'] * (n - 2) / sg) ** 2 + 1 - 1e-2 - 0.01 * np.abs(g2)
    q = np.where(bad, BAD, q)
    o['f14'] = np.where(one, np.where(d['f14'] == 0, 2.0, BAD), q)
    nd = d['f08']
    ok = (
        (nd <= V)
        & (N >= V + nd * (nd - 1) / 2)
        & (k3 >= nd - 3)
        & ((nd == 1) == one)
        & (N >= V + 3 * k3 + np.maximum(np.minimum(nd - k3, 3) - 1, 0) * 0)
    )
    q = np.where((N - V <= 2), np.where(nd == 1 + (N > V), 1.5, np.where(N > V, -3, BAD)), 0.0)
    o['f08'] = np.where(ok, q, BAD)
    ng = V - 1
    x = d['f07'] * ng
    e = ng * 0.5e-4
    S = np.rint(x)
    ok = np.abs(x - S) <= e * 1.03 + 1e-6
    q = ev(ok, np.minimum(1, 2 * e))
    q = np.where((x > 300 + e) | (x < 1 - e), BAD, q)
    o['f07'] = q
    s = d['f12']
    g = s * s * (ng - 1) + S * S / ng
    e2 = 2 * s * (ng - 1) * 0.5e-3 + 1e-6
    t = (g - S) / 2
    ok = (
        (np.abs(t - np.rint(t)) * 2 <= e2 * 1.03 + 1e-4) & (g >= S * S / ng - 1e-6) & (g <= S * S + e2 + 1e-3)
    )
    q = ev(ok, np.minimum(1, e2))
    q[(e >= 0.5) & ok] = 0
    o['f12'] = q
    g = np.where(e2 < 1, np.rint(t) * 2 + S, g)
    y = d['f01']
    E = S - (y - 1)
    tl = np.floor(e * 1.03 + 0.5) + 0.01
    ok = (
        (y <= V)
        & (E >= -tl)
        & (g - S >= 2 * E - e2 - 3 * tl)
        & (g - S <= (E + tl) * (E + tl + 1) + e2 + 3 * tl)
    )
    o['f01'] = np.where(ok, W['yr'](V, S, y), BAD)
    T = 1 + d['f06']
    h = V // 2
    D = np.maximum(2 * V / np.maximum(y, 1), 3.0)
    L = np.zeros(len(V))
    nx = int(60)
    for j in range(nx):
        n1 = h - j
        use = (n1 >= 1) & (j <= D * 3)
        n1 = np.maximum(n1, 1)
        n2 = V - n1
        a = np.rint(T * N * n1 / (n2 + T * n1))
        b = N - a
        rr = (a / n1) / (np.maximum(b, 1) / n2)
        ok = use & (np.abs(rr - T) <= 0.52e-5 + 2e-7 * T) & (a >= n1) & (b >= n2)
        c = np.minimum(1, 1e-5 / np.maximum(T * (1 / np.maximum(a, 1) + 1 / np.maximum(b, 1)), 1e-9))
        L += np.where(ok, W['cut'](V, y, j) / c, 0)
    q = np.log(np.maximum(L, 1e-9))
    wide = V > 400
    o['f06'] = np.where(
        one,
        np.where(d['f06'] == 0, 1.5, BAD),
        np.where(
            wide, np.clip(q, 0, 3) * 0, np.where(L <= 0, np.where(V < 60, BAD, -2.0), np.clip(q, -3, 9))
        ),
    )
    return o


def fit(R):
    d = decode(R)
    V, y = d['f02'], d['f01']
    S = np.rint(d['f07'] * (V - 1))
    lv = np.log(V)
    E = np.maximum(S + 1 - y, 0)
    le = np.log1p(E)

    def yr(v, s, yy):
        """log p(E | V) / p(E): E = span + 1 - years, both smoothed with kernels"""
        a = np.log(np.maximum(v, 6))
        b = np.log1p(np.maximum(s + 1 - yy, 0))
        o = np.zeros(len(a))
        h1, h2 = 0.35, 0.25
        for i in range(0, len(a), 2000):
            K = np.exp(-0.5 * ((b[i : i + 2000, None] - le[None]) / h2) ** 2)
            w = np.exp(-0.5 * ((a[i : i + 2000, None] - lv[None]) / h1) ** 2)
            o[i : i + 2000] = np.log(((K * w).sum(1) + 0.02) / (w.sum(1) + 0.1) + 1e-9) - np.log(
                K.mean(1) + 0.02
            )
        return np.clip(o, -4, 3)

    def cut(v, yy, j):
        """prior of the split point floor(V/2) - j: 0 without ties, otherwise spread over the events of the median year"""
        c = np.maximum(v / np.maximum(yy, 1) * 1.3 - 0.6, 0.12)
        return np.where(
            j == 0,
            1 / (1 + c * 0.8),
            (1 - 1 / (1 + c * 0.8))
            * np.exp(-(j - 1) / np.maximum(c * 1.2, 0.5))
            * (1 - np.exp(-1 / np.maximum(c * 1.2, 0.5))),
        )

    g = np.arange(6, VM + 1)
    lg = np.log(g)
    pv = np.zeros(len(g))
    for a in lv:
        pv += np.exp(-0.5 * ((lg - a) / 0.08) ** 2) / g
    m = (V <= VM).mean()
    pv = pv / pv.sum() * m
    return dict(yr=yr, cut=cut, pv=pv, rest=1 - m)


def hidden(d, W):
    """evidence for one hidden V behind several columns, f02 not used: log sum_V p(V) prod ok/chance"""
    g = np.arange(6, VM + 1).astype(float)[None]
    pv = W['pv'][None]
    n = len(d['f02'])
    names = ['f03', 'f04', 'f07', 'f15', '34', '37', '47', '3s', '4s', '7s', '347s']
    o = {k: np.zeros(n) for k in names}
    for i in range(0, n, 1000):
        s = slice(i, i + 1000)
        q = {k: v[s][:, None] for k, v in d.items()}
        L = {}
        k, p = fr(q['f03'], g, 0.5e-5)
        L['3'] = k / p
        k, p = fr(q['f04'], g, 0.5e-4)
        L['4'] = k / p
        k, p = fr(q['f07'], g - 1, 0.5e-4)
        S = np.rint(q['f07'] * (g - 1))
        z = q['f12']
        G2 = z * z * (g - 2) + S * S / (g - 1)
        e = 2 * z * (g - 2) * 0.5e-3 + 1e-6
        t = (G2 - S) / 2
        L['7'] = k / p * ((np.abs(t - np.rint(t)) * 2 <= e * 1.03 + 1e-4) / np.minimum(1, e)) * (S <= 300)
        k, p, _, _ = sdq(q['f15'], g, q['f09'], 0.5e-4)
        L['s'] = np.where(q['f15'] == 0, (g == q['f09']) * 30.0, k / p) * (g <= q['f09'])
        z3 = q['f03'] == 0
        L['3'] = np.where(z3, 1.0, L['3'])
        r = W['rest']
        for nm in names:
            P = pv

        def f(*a):
            P = pv
            for x in a:
                P = P * L[x]
            return np.log(P.sum(1) + r + 1e-4)

        o['f03'][s], o['f04'][s], o['f07'][s], o['f15'][s] = f('3'), f('4'), f('7'), f('s')
        o['34'][s], o['37'][s], o['47'][s], o['3s'][s], o['4s'][s], o['7s'][s], o['347s'][s] = (
            f('3', '4'),
            f('3', '7'),
            f('4', '7'),
            f('3', 's'),
            f('4', 's'),
            f('7', 's'),
            f('3', '4', '7', 's'),
        )
    return o


def counts(d, M=1500):
    """donor counts (donor.py): which V fits f03, f04, f07 (with f12) and the pair f09, f15 taken alone, how far is it from f02"""
    from donor import donor

    N = np.arange(6, M + 1).astype(float)
    g = N[None]
    n = len(d['f02'])
    O = []
    for i in range(0, n, 1000):
        q = {k: v[i : i + 1000][:, None] for k, v in d.items()}
        ok = {}
        ok['3'] = fr(q['f03'], g, 0.5e-5)[0] & (q['f03'] > 0)
        ok['4'] = fr(q['f04'], g, 0.5e-4)[0] & (q['f04'] > 0)
        k7 = fr(q['f07'], g - 1, 0.5e-4)[0]
        S = np.rint(q['f07'] * (g - 1))
        ok['7'] = k7 & (S <= 300)
        z = q['f12']
        G2 = z * z * (g - 2) + S * S / (g - 1)
        e = 2 * z * (g - 2) * 0.5e-3 + 1e-6
        t = (G2 - S) / 2
        ok['t'] = ok['7'] & (np.abs(t - np.rint(t)) * 2 <= e * 1.03 + 1e-4) & (G2 >= S * S / (g - 1) - 1e-6)
        ok['s'] = sdq(q['f15'], g, q['f09'], 0.5e-4)[0] & (g <= q['f09']) & (q['f15'] > 0)
        O.append(
            pd.DataFrame(
                donor(
                    ok,
                    q['f02'][:, 0],
                    N,
                    'a34c_',
                    pairs=[
                        ('3', '4'),
                        ('3', '7'),
                        ('4', '7'),
                        ('3', 's'),
                        ('4', 's'),
                        ('t', 's'),
                        ('3', 't'),
                        ('4', 't'),
                    ],
                )
            )
        )
    return {k: v.values for k, v in pd.concat(O, ignore_index=True).items()}


def feats(R, D):
    W = fit(R)
    d = decode(D)
    o = links(d, W)
    f = {'a34_all': np.clip(sum(o.values()), -40, 40)}
    f.update({'a34_' + k: v for k, v in o.items()})
    f['a34_bad'] = sum((v <= BAD) * 1.0 for v in o.values())
    h = hidden(d, W)
    f.update({'a34_h' + k: np.clip(h[k], -9, 25) for k in ('f03', 'f04', 'f07', 'f15')})
    f.update(
        {
            'a34_h'
            + k: np.clip(h[k], -9, 25)
            - sum(np.clip(h[{'3': 'f03', '4': 'f04', '7': 'f07', 's': 'f15'}[c]], -9, 25) for c in k)
            for k in ('34', '37', '47', '3s', '4s', '7s')
        }
    )
    f.update(counts(d))
    return pd.DataFrame(f).astype(np.float32)
