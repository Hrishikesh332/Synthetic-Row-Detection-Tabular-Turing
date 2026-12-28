"""T01: a row = n list entries (n = f16 + 5) with three hidden lists (quantity, price, amount).
  quantity (whole numbers x): standard error f17 (3 decimals), skewness f09 and kurtosis f05 (adjusted, 3 decimals), f03/4 + 1 = number of different values:  V = n^2 (n-1) se^2 = n*sum(x^2) - S^2 whole with whole sums of cubes and fourth powers for some sum S;  one quantity only: f03 = f17 = 0, skewness = kurtosis = 0, and price and amount have the same skewness and kurtosis
  price: skewness f10, kurtosis f02;  amount: skewness f07, kurtosis f22;  for each of the three lists  kurtosis >= f(skewness, n),  |skewness| <= sqrt(n),  kurtosis <= n
  f08 = a/n (5 decimals), a = largest multiplicity, f21 + 1 = d different entries: a + d <= n + 1, a * d >= n;   f23 = b/n (percent, 2 decimals)
All released real rows pass.  feats(R, D): zeros and steps are constants of the released real rows, nothing fitted per call; no labels, no row order.   evidence: + log(1/chance) passed, - 6 failed, 0 cannot be made"""

import numpy as np, pandas as pd
from numba import njit
from arith21 import code, ev, cand_frac, donors

C = dict(
    f02=(-0.333273237, 2.6197190966e-05),
    f03=(-1.42384071, 0.037527647693),
    f05=(-0.509149591, 3.8799607628e-05),
    f07=(-6.919414872, 0.00050081130332),
    f08=(-0.979583238, 0.00013404505806),
    f09=(-3.868252759, 0.00050072454721),
    f10=(-2.262854429, 0.00048022079273),
    f12=(-0.913932921, 0.031633884116),
    f16=(-0.42297693, 0.0058950906656),
    f17=(-0.072083184, 1.7044459611e-05),
    f21=(-0.686101844, 0.013161475986),
    f22=(-0.563663146, 4.6705326864e-05),
    f23=(-1.112153981, 0.0006780049845),
)


@njit(cache=True)
def sesk(n, se, G1, G2, ds, e3, e4, cmax=100000):
    """n whole numbers with standard error se, adjusted skewness G1 and kurtosis G2, sum unknown: hits and expected chance hits over all sums mod n and all V in reach"""
    if n < 4:
        return 0.0, 1.0
    f = n * n * (n - 1.0)
    a = f * max(se - ds, 0.0) ** 2
    b = f * (se + ds) ** 2
    s3 = (n - 2.0) / np.sqrt(n * (n - 1.0))
    s4 = (n - 2.0) * (n - 3.0) / ((n - 1.0) * (n + 1.0))
    g2 = ((G2 * (n - 2.0) * (n - 3.0) / (n - 1.0)) - 6) / (n + 1.0) + 3
    E = 0.0
    H = 0.0
    if (b - a) / 2 > cmax:
        return 1.0, 1.0
    v2 = se * se * (n - 1.0)
    w0 = e3 * s3 * n * v2**1.5
    w40 = e4 * s4 * n * v2 * v2
    if min(1.0, w0 / 3) * min(1.0, w40 / 6) * (b - a) / 2 >= 12:
        return 1.0, 1.0
    for S in range(n):
        q0 = max(int(np.ceil((a - 1e-6 + S * float(S)) / n)), S)
        q0 += (q0 - S) % 2
        Q = q0
        mu = S / n
        while True:
            V = n * float(Q) - S * float(S)
            if V > b + 1e-6:
                break
            if V > 0:
                m2 = V / n / n
                f3 = s3 * m2**1.5 * n
                P = G1 * f3 + 3.0 * S * Q / n - 2.0 * S * mu * mu
                w = e3 * f3 + 1e-9 * abs(P) + 1e-7
                w4 = e4 * s4 * n * m2 * m2
                E += min(1.0, w / 3) * min(1.0, w4 / 6)
                z = np.rint((P - S) / 6)
                if abs(P - S - 6 * z) <= w:
                    P3 = S + 6 * z
                    q = n * g2 * m2 * m2 + 4 * mu * P3 - 6 * mu * mu * Q + 3 * n * mu**4
                    w4 += 1e-9 * abs(q) + 1e-7
                    z4 = np.rint((q - Q) / 12)
                    if abs(q - Q - 12 * z4) <= w4:
                        H += 1
            Q += 2
    return H, E


@njit(cache=True)
def quantity(n, se, G1, G2, ds):
    o = np.zeros((len(n), 2))
    for i in range(len(n)):
        if se[i] <= 0:
            continue
        h, e = sesk(n[i], se[i], G1[i], G2[i], ds[i], 0.52e-3, 0.52e-3)
        o[i, 1] = e
        o[i, 0] = -6.0 if h == 0 else min(8.0, np.log(max(h / max(e, 1e-6), 1.0)))
    return o


def shape(a, b, n):
    """excess of the 4th standardised moment over its lower limit (>= 0 for real lists)"""
    g1 = a * (n - 2) / np.sqrt(n * (n - 1))
    return (b * (n - 2) * (n - 3) / (n - 1) - 6) / (n + 1) + 3 - g1 * g1 - 1


def frac0(k, n, D, tol=0.505):
    """k = D * a / n rounded: evidence and a; the value 0 fits every n"""
    a = np.rint(k * n / D)
    return (
        np.where(
            k == 0,
            0.0,
            np.where(
                (np.abs(D * a / n - k) <= tol) & (a <= n) & (a >= 0),
                np.minimum(7.0, -np.log(np.minimum(1, 1.01 * n / D))),
                -6.0,
            ),
        ),
        a,
    )


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    ni = np.clip(K['f16'] + 5, 2, 20000).astype(np.int64)
    n = ni.astype(float)
    f = {}
    p8, a = frac0(K['f08'] + 783, n, 1e5)
    p23, b = frac0(K['f23'], n, 1e4)
    d = K['f21'] + 1
    q = K['f03'] / 4
    la = np.where((a + d <= n + 1) & (a * d >= n), np.where(a + d == n + 1, 1.0, 0.2), -6.0)
    g = [(K['f10'] - 2646) / 1e3, (K['f09'] - 5711) / 1e3, (K['f07'] - 12316) / 1e3]
    k = [(K['f02'] - 3333) / 1e3, (K['f05'] - 3333) / 1e3, (K['f22'] - 3328) / 1e3]
    se = np.maximum(K['f17'], 0) / 1e3
    Q = quantity(
        ni, se, g[1], k[1], 0.515e-3 + 1.2e-7 * np.abs(D['f17'].values.astype(float)) / 1.7044459611e-5 * 1e-3
    )
    zq = (q == 0) * 1 + (K['f17'] == 0) + ((K['f09'] == 5711) & (K['f05'] == 3333))
    con = np.where(zq == 0, 0.1, np.where(zq == 3, 3.0, -6.0))
    same = (np.abs(g[0] - g[2]) <= 0.0021) & (np.abs(k[0] - k[2]) <= 0.0021)
    con = np.where((zq == 3) & ~same, -6.0, con)
    cnt = np.where((q + 1 > n) | (K['f12'] > n - 2) | (d > n) | (np.abs(q - np.rint(q)) > 0.01), -6.0, 0.2)
    A = dict(p8=p8, p23=p23, la=la, q=Q[:, 0], con=con, cnt=cnt)
    for i, c in enumerate('pqa'):
        s = shape(g[i], k[i], n)
        m = np.maximum(np.abs(g[i]) / np.sqrt(n), k[i] / n)
        A['s' + c] = np.where((s < -0.004 - 4e-3 * np.abs(g[i])) | (m > 1.002), -6.0, 0.7)
        f['x_' + c] = np.sign(s) * np.log1p(np.minimum(np.abs(s) * 10, 1e5))
        f['m_' + c] = np.clip(m, -1, 5)
    f0 = {}
    f0['a_all'] = sum(A.values())
    f0['a_bad'] = sum((v <= -5.9) * 1.0 for v in A.values())
    f0.update({'a_' + c: v for c, v in A.items()})
    f0.update(f)
    f = f0
    f['r_ad'] = np.log(np.maximum(n + 1 - a - d, 0) + 1) - np.log(n)
    f['b_a'] = np.log((b + 1) / (np.maximum(a, 0) + 1))
    f['e_q'] = np.log(np.clip(Q[:, 1], 1e-4, 20))
    N = np.arange(5, 601.0)
    out = ni > 600
    ok = {'f08': cand_frac(K['f08'] + 783, 1e5, N), 'f23': cand_frac(K['f23'], 1e4, N)}
    for c, x in donors(ok, np.minimum(n, 600), N).items():
        if c not in ('g_m', 't_all'):
            f[c] = np.where(out, 0.0, x)
    return pd.DataFrame(f).astype(np.float32)
