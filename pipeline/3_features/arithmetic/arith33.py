"""T33: every row summarises n hidden sales lines (quantity q whole, price p with 2 decimals, revenue q * p, date and time).  In whole steps above the smallest released value:
  f03 = 1000 a / n and f14 = 1000 m / n (two shares with the same hidden n), f09 + 3 = D distinct partners <= n, (f01 + 16) / 100 = mean gap in days, times n - 1 = total span (at most 555 days, nearly whole days),
  price: f11 range (.01), f16 SD (.001), f10 skewness, f17 excess kurtosis (.01);  quantity: f05 range, f12 SD (.1), f18 - 72927 sum, f15 + 1 distinct values;  revenue: f04 - 7275 mean (.1), f07 SD (.1), f08 skewness (.01), f13 quartile distance (.01).
The evidence sums over the hidden n.  feats(R, D): all distributions (n given D, the two shares, the span) are fitted on the reference rows R only."""

import numpy as np, pandas as pd
from scipy.special import gammaln, betaln
from scipy.optimize import minimize
from arith03 import ksg

S = dict(
    f01=(-0.717957, 6.632518, 10506),
    f03=(-1.639836, 6.453241, 625),
    f04=(-8.185500, 2.727421, 9877),
    f05=(-0.217041, 43.968474, 74455),
    f07=(-0.182783, 40.570224, 75700),
    f08=(-4.161507, 7.595249, 3926),
    f09=(-0.953288, 3.889981, 442),
    f10=(-5.712653, 12.332850, 4267),
    f11=(-0.037816, 10.748920, 814275),
    f12=(-0.195402, 34.472805, 72787),
    f13=(-0.081629, 1.004835, 17368),
    f14=(-1.310991, 2.867231, 1000),
    f15=(-1.354823, 8.015847, 79),
    f16=(-0.041805, 3.427054, 329721),
    f17=(-0.281854, 33.776302, 112308),
    f18=(-17.635874, 15.325153, 139363),
)
NM = 800
N = np.arange(4, NM + 1)
FL = -7.0
SP = 555.0


def dec(X):
    return {c: (X[c].values.astype(float) - a) / (b - a) * k for c, (a, b, k) in S.items()}


A = np.concatenate([np.arange(n + 1) for n in N])
NN = np.repeat(N, N + 1)
KK = np.rint(1000 * A / NN).astype(int)
JJ = NN - N[0]
BASE = gammaln(NN + 1) - gammaln(A + 1) - gammaln(NN - A + 1)
I0 = np.arange(NM + 2)


def share_table(al, be):
    """P(k | n), k = share in 1/1000 of a beta-binomial count; rows k = 0..1000, columns n"""
    l = BASE + gammaln(I0 + al)[A] + gammaln(I0 + be)[NN - A] - gammaln(I0 + al + be)[NN] - betaln(al, be)
    return np.bincount(KK * len(N) + JJ, np.exp(l), 1001 * len(N)).reshape(1001, len(N))


def prior_table(m0, p, r, DM=520):
    D = np.arange(DM)[:, None] + 3.0
    x = N[None] - D
    m = np.exp(m0) * D**p
    rr = np.exp(r)
    y = np.maximum(x, 0)
    l = (
        gammaln(I0 + rr)[y.astype(int)]
        - gammaln(rr)
        - gammaln(I0 + 1)[y.astype(int)]
        + rr * np.log(rr / (rr + m))
        + y * np.log(m / (rr + m))
    )
    P = np.where((x >= 0) & (N[None] >= 6), np.exp(l), 0)
    return P / np.maximum(P.sum(1, keepdims=True), 1e-300)


T0 = [-2.677, 1.396, 0.606, 2.077, 3.999, 0.0, 0.587]


def two_valued(nmax=400):
    """skewness and kurtosis (rounded) of n values with only two different numbers: j times the larger one"""
    n = np.repeat(np.arange(5, nmax + 1), np.arange(4, nmax))
    j = np.concatenate([np.arange(1, m) for m in range(5, nmax + 1)])
    p = j / n
    q = 1 - p
    G1 = (q - p) / np.sqrt(p * q) * np.sqrt(n * (n - 1.0)) / (n - 2.0)
    G2 = (n - 1.0) / ((n - 2.0) * (n - 3.0)) * ((n + 1.0) * (1 - 6 * p * q) / (p * q) + 6)
    a, b = np.rint(G1 * 100).astype(int), np.rint(G2 * 100).astype(int)
    d = {}
    for x, y, m, i in zip(a, b, n, j):
        d.setdefault((x, y), []).append((m, i))
    return d


TV = two_valued()
W = 0.14


def frac(phi, n):
    return 1 + 2 * sum(
        np.exp(-2 * (np.pi * W * m) ** 2) * np.sinc(m * (n - 1) * 0.01) * np.cos(2 * np.pi * m * phi)
        for m in (1, 2, 3)
    )


def feats(R, D):
    r, d = dec(R), dec(D)
    ki = lambda v, hi: np.clip(np.rint(v), 0, hi).astype(int)
    f = lambda x: (ki(x['f03'], 1000), ki(x['f14'], 1000), ki(x['f09'], 519), (np.rint(x['f01']) + 16) / 100)
    a3, a4, aD, ag = f(r)

    def nll(t):
        return -np.log(
            np.maximum(
                (
                    prior_table(*t[:3])[aD]
                    * share_table(*np.exp(t[3:5]))[a3]
                    * share_table(*np.exp(t[5:7]))[a4]
                ).sum(1),
                1e-9,
            )
        ).mean()

    t = minimize(
        nll,
        T0,
        method='Nelder-Mead',
        options=dict(
            maxfev=40,
            initial_simplex=np.vstack([T0] + [np.array(T0) + np.eye(7)[i] * 0.15 for i in range(7)]),
        ),
    ).x
    PD, B3, B4 = prior_table(*t[:3]), share_table(*np.exp(t[3:5])), share_table(*np.exp(t[5:7]))
    post = PD[aD] * B3[a3] * B4[a4]
    post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
    cl = np.digitize(N, [15, 40, 120])
    edges = np.r_[np.arange(0, 510, 30), 510, 525, 540, 548, SP + 1.5]
    H = np.zeros((4, len(edges) - 1))
    sp = ag[:, None] * (N[None] - 1)
    b = np.digitize(sp, edges) - 1
    ok = (b >= 0) & (b < H.shape[1])
    for c in range(4):
        m = ok & (cl[None] == c)
        H[c] = np.bincount(b[m], post[m], H.shape[1])
    H = (
        H
        + 0.02 * H.sum(1, keepdims=True) * np.diff(edges) / np.diff(edges).sum()
        + 0.3 * np.diff(edges) / np.diff(edges).sum()
    )
    H /= H.sum(1, keepdims=True)
    H /= np.diff(edges)

    def gap(g):
        s = g[:, None] * (N[None] - 1)
        b = np.digitize(s, edges) - 1
        ok = (b >= 0) & (b < H.shape[1])
        return (
            np.where(ok, H[cl[None], np.where(ok, b, 0)] * (N[None] - 1) * 0.01 * frac(s, N[None]), 0) + 1e-9
        )

    marg = PD[aD].mean(0)
    m3, m4 = B3 @ marg, B4 @ marg
    k3, k4, kD, g = f(d)
    O = {
        k: np.zeros(len(k3))
        for k in ('j', 'd3', 'd4', 'd34', 'a3', 'a4', 'g', 'gd', 'n', 'pn', 'tv', 'tvn', 'all')
    }
    s3 = np.convolve(np.bincount(a3, minlength=1001) + 0.02, np.ones(41) / 41, 'same') / len(a3)
    s4 = np.convolve(np.bincount(a4, minlength=1001) + 0.02, np.ones(41) / 41, 'same') / len(a4)
    lg = lambda x: np.log(np.maximum(x, 1e-12))
    for i in range(0, len(k3), 1500):
        u = slice(i, i + 1500)
        P, x3, x4, y = PD[kD[u]], B3[k3[u]], B4[k4[u]], gap(g[u])
        M = marg[None]
        q3, q4 = m3[k3[u]], m4[k4[u]]
        qg = (M * y).sum(1)
        O['j'][u] = lg((M * x3 * x4).sum(1)) - lg(q3) - lg(q4)
        O['d3'][u] = lg((P * x3).sum(1)) - lg(q3)
        O['d4'][u] = lg((P * x4).sum(1)) - lg(q4)
        P34 = P * x3 * x4
        O['d34'][u] = lg(P34.sum(1)) - lg(q3) - lg(q4)
        O['a3'][u] = lg(q3) - lg(s3[k3[u]])
        O['a4'][u] = lg(q4) - lg(s4[k4[u]])
        O['gd'][u] = lg((P * y).sum(1)) - lg(qg)
        full = P34 * y
        z = full.sum(1)
        O['g'][u] = lg(z) - lg(P34.sum(1)) - lg(qg)
        O['all'][u] = lg(z) - lg(q3) - lg(q4) - lg(qg)
        bad = z < 1e-22
        full[bad] = P[bad]
        full /= np.maximum(full.sum(1, keepdims=True), 1e-300)
        O['n'][u] = (full * np.log(N)[None]).sum(1)
        O['pn'][u] = (full**2).sum(1)
        sk, ku = np.rint(d['f10'][u]).astype(int) - 1281, np.rint(d['f17'][u]).astype(int) - 333
        for w, (p, q) in enumerate(zip(sk, ku)):
            h = TV.get((p, q))
            if h:
                O['tv'][i + w] = 1
                O['tvn'][i + w] = np.log(0.03 + sum(full[w, n - N[0]] for n, _ in h if n <= NM))
    n = np.exp(O['n'])
    rd = lambda c: np.rint(d[c])
    L = lambda x, e: np.log(np.maximum(x, 0) + e)

    def der(x, n):
        rp, sp_, rq, sq, Q, mr, sr, iq, sk, ku, sr3, dq = [
            np.rint(x[c])
            for c in ('f11', 'f16', 'f05', 'f12', 'f18', 'f04', 'f07', 'f13', 'f10', 'f17', 'f08', 'f15')
        ]
        Q = Q - 72927
        mr = (mr - 7275) / 10
        mq = np.where(Q > 0, Q / n, np.nan)
        lp = np.log((rp / 100 + 0.005) / (sp_ / 1000 + 0.0015))
        lq = np.log((rq + 0.05) / (sq / 10 + 0.02))
        cr = np.log((sr / 10 + 0.05) / np.maximum(np.abs(mr), 0.05))
        cq = np.log((sq / 10 + 0.05) / np.maximum(np.abs(Q) / n, 0.02))
        cp = np.log((sp_ / 1000 + 0.0005) * np.maximum(np.abs(Q), 0.5) / n / np.maximum(np.abs(mr), 0.05))
        return dict(
            lp=lp,
            lq=lq,
            cr=cr,
            cq=cq,
            cp=cp,
            rq=cr - cq,
            rt=cr - 0.5 * np.log(np.exp(2 * cq) + np.exp(2 * cp)),
            sp=np.arcsinh((sk - 1281) / 100.0),
            kp=np.log(np.maximum((ku - 333) / 100.0 + 3.2, 0.1)),
            sr=np.arcsinh((sr3 - 1020) / 100.0),
            iq=np.log((iq / 100 + 0.02) / (sr / 10 + 0.05)),
            dq=np.log(dq + 1),
            sg=np.sign(Q) * (mr > 0),
            pz=((rp == 0) * 1 + (sp_ == 0) * 1 + ((sk == 1281) & (ku == 333)) * 1),
            qz=((rq == 0) * 1 + (sq == 0) * 1 + (dq == 0) * 1),
        )

    nr = np.exp((post * np.log(N)[None]).sum(1))
    nr = np.where(post.sum(1) > 0, nr, ag * 0 + 20)
    x, y = der(r, nr), der(d, n)
    l = 0.5 * np.log(n)
    lr = 0.5 * np.log(nr)
    G = lambda c, k: ksg([x[a] if a != 'n' else lr for a in c], [y[a] if a != 'n' else l for a in c], k)
    k1, k2, k3_, k4_ = (
        G(('lp', 'sp', 'kp', 'n'), 6),
        G(('cr', 'cq', 'cp'), 6),
        G(('lq', 'cq', 'dq', 'n'), 6),
        G(('sr', 'iq', 'cr'), 6),
    )
    zero = (y['pz'] % 3 > 0) * 1.0 + (y['qz'] % 3 > 0) * 1.0
    cl_ = lambda v, a=FL, b=7.0: np.clip(v, a, b)
    PL = np.log(PD + 1e-12)
    PL = np.maximum(PL - PL.max(1, keepdims=True), -12.0)
    lM = np.log(marg + 1e-9)
    LN = np.log(N)
    mD = (PD * LN[None]).sum(1)
    q = len(k3)
    W = {c: np.zeros(q) for c in ('d3', 'd4', 'd34', 'r3', 'r4', 'r34', 'm34', 'dt', 'dt3', 'dt4', 'up')}
    IN = np.arange(len(N))
    for i in range(0, q, 1500):
        u = slice(i, i + 1500)
        P = PL[kD[u]]
        o3, o4 = B3[k3[u]] > 0, B4[k4[u]] > 0
        me = mD[kD[u]]
        a = np.arange(len(P))
        for c, o in (('3', o3), ('4', o4), ('34', o3 & o4)):
            z = np.where(o, P - 1e-3 * np.abs(LN[None] - me[:, None]), -99.0)
            j = z.argmax(1)
            W['r' + c][u] = np.maximum(z[a, j], -12)
            W['d' + c][u] = LN[j] - me
        j = (lM[None] + np.log(B3[k3[u]] + 1e-12) + np.log(B4[k4[u]] + 1e-12)).argmax(1)
        W['m34'][u] = LN[j] - me
        W['up'][u] = np.log(SP / np.maximum(g[u], 0.01) + 1) - me
        sk, ku = np.rint(d['f10'][u]).astype(int) - 1281, np.rint(d['f17'][u]).astype(int) - 333
        for w, (p_, q_) in enumerate(zip(sk, ku)):
            h = [n_ - N[0] for n_, _ in TV.get((p_, q_), ()) if n_ <= NM]
            for c, ok_ in (('dt', None), ('dt3', o3), ('dt4', o4)):
                v = [LN[x] - me[w] for x in h if ok_ is None or ok_[w, x]]
                W[c][i + w] = min(v, key=abs) if v else 3.5
    low = lambda v: np.log(np.maximum(v, 1.0))
    b1 = low(np.maximum(np.sinh(y['sp']) ** 2, np.exp(y['kp']) - 3.2)) - mD[kD]
    b2 = low(np.sinh(y['sr']) ** 2) - mD[kD]
    b3 = 2 * y['lp'] - np.log(2.0) - mD[kD]
    b4 = 2 * y['lq'] - np.log(2.0) - mD[kD]
    DN = {
        'dn_3': W['d3'],
        'dn_14': W['d4'],
        'dn_314': W['d34'],
        'dr_3': W['r3'],
        'dr_14': W['r4'],
        'dr_314': W['r34'],
        'dn_m': W['m34'],
        'dn_tv': W['dt'],
        'dn_tv3': W['dt3'],
        'dn_tv14': W['dt4'],
        'dn_up': W['up'],
        'dn_low': np.maximum(b1, b3),
        'dn_lowr': b2,
        'dn_lowq': b4,
        'dn_fit': (W['r3'] > -3) * 1.0 + (W['r4'] > -3) + (np.abs(W['dt']) < 0.4) + (W['up'] > -0.05),
    }
    F = dict(
        a33_all=np.clip(
            np.clip(O['all'], -10, 12)
            + np.clip(k1, -4, 6)
            + np.clip(k2, -4, 6)
            + np.clip(k3_, -4, 6)
            - 4 * zero,
            -25,
            25,
        ),
        a33_n=cl_(O['all'], -10, 12),
        a33_j=cl_(O['j']),
        a33_d3=cl_(O['d3']),
        a33_d4=cl_(O['d4']),
        a33_g=cl_(O['g']),
        a33_a3=cl_(O['a3']),
        a33_a4=cl_(O['a4']),
        a33_tv=O['tvn'],
        a33_ln=O['n'],
        a33_nD=O['n'] - np.log(kD + 3.0),
        a33_lp=y['lp'] - l,
        a33_sp=np.abs(np.sinh(y['sp'])) / np.exp(l),
        a33_sr=np.abs(np.sinh(y['sr'])) / np.exp(l),
        a33_lq=y['lq'] - l,
        a33_rq=np.clip(y['rq'], -5, 5),
        a33_rt=np.clip(y['rt'], -5, 5),
        a33_k1=k1,
        a33_k2=k2,
        a33_k3=k3_,
        a33_k4=k4_,
        a33_zero=zero,
    )
    F.update({c: np.clip(v, -12, 12) for c, v in DN.items()})
    return pd.DataFrame(F).fillna(0).astype(np.float32)
