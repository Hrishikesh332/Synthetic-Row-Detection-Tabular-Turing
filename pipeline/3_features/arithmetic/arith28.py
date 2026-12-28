"""T28: summaries of a hidden list of n whole numbers, two versions of the list (library and explanation in arith20.py).
  n = f01 + 8;  version b: mean f06 (3 decimals), standard error f11, skewness f13, kurtosis f09, ratio of the means of the two halves f05;  version a: sum f04, standard error f15, skewness f14, kurtosis f02, ratio f08 (4 decimals each)
  f03, f12 = 100*a/n (2 decimals).   feats(R, D): see arith20.py; every check + log(1/chance) or -6 or 0 (cannot be made); zeros and steps are constants of the released real rows
  donor counts (arith21.donors): which other n' does a single copied value belong to, how near is it to n, which columns share one"""

import numpy as np, pandas as pd
from arith20 import chain, hidden, whole, code, pairs_equal
from arith21 import cand_frac, donors

C = dict(
    f01=(-1.043302911, 0.026919503815),
    f02=(-1.661363667, 5.0367262382e-05),
    f03=(-1.423785476, 0.00049065415849),
    f04=(-0.983558991, 0.0039097201491),
    f05=(-2.840560992, 0.00041211163606),
    f06=(-2.351886394, 0.00063548419424),
    f08=(-2.81028641, 0.00040526989272),
    f09=(-1.789102405, 5.9978824315e-05),
    f11=(-1.487005888, 0.000417185596),
    f12=(-1.464531401, 0.00048601029088),
    f13=(-4.192755583, 0.0001695555304),
    f14=(-3.757281193, 0.00015688731687),
    f15=(-1.495951508, 0.00040355934892),
)


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    n = np.maximum(K['f01'] + 8, 1).astype(np.int64)
    r = np.sqrt(n)
    m = K['f06'] + 556
    Tb = np.maximum(np.rint(m * n / 1000) + n, 1).astype(np.int64)
    Ta = np.maximum(K['f04'] + 14, 1).astype(np.int64)
    f = {}
    lim = lambda se: (np.maximum(se - 0.5, 0) / 1e4 * r, (se + 0.5) / 1e4 * r)
    lb, hb = lim(K['f11'] + 1010)
    la, ha = lim(K['f15'] + 1061)
    mean = whole(m, n, 1000)
    p1, p2 = whole(K['f03'], n, 1e4), whole(K['f12'], n, 1e4)
    B = chain(n, Tb, lb, hb, K['f13'] - 18884.0, K['f09'] - 25714.0, K['f05'] + 2955.0)
    A = chain(n, Ta, la, ha, K['f14'] - 17146.0, K['f02'] - 25714.0, K['f08'] + 2955.0)
    d = Ta - Tb
    eq = pairs_equal(
        [
            (K['f11'] + 1010, K['f15'] + 1061),
            (K['f13'] - 18884, K['f14'] - 17146),
            (K['f09'], K['f02']),
            (K['f05'], K['f08']),
        ]
    )
    link = np.where(d < 0, -6.0, np.where((d == 0) == (eq == 4), 1.5, -3.0))
    L = [mean, link, p1, p2] + [B[:, j] for j in range(4)] + [A[:, j] for j in range(4)]
    f['a_all'] = sum(np.clip(x, -6, 4) for x in L)
    f['a_bad'] = sum((x < 0) * 1.0 for x in L)
    f['a_mean'], f['a_link'], f['a_d'], f['a_p1'], f['a_p2'], f['a_eq'] = (
        mean,
        link,
        np.sign(d) * np.log1p(np.abs(d)),
        p1,
        p2,
        eq,
    )
    for nm, E in (('a', A), ('b', B)):
        for j, c in enumerate(('sd', 'sk', 'ku', 'ha')):
            f[f'a_{nm}{c}'] = E[:, j]
    H = hidden(n, Tb, lb, hb, K['f13'] - 18884.0, K['f09'] - 25714.0, K['f05'] + 2955.0, -1.5, 1.5)
    f['a_bhit'] = H[:, 0]
    f['a_bfree'] = np.where(H[:, 3] > 0, np.clip(-H[:, 2] + np.log(np.maximum(H[:, 3], 1)) - 1, 0, 9), -6.0)
    N = np.arange(8, 301.0)
    ok = dict(f03=cand_frac(K['f03'], 1e4, N), f06=cand_frac(m, 1e3, N), f12=cand_frac(K['f12'], 1e4, N))
    W = N * N * (N - 1)

    def pair(T, se):
        s = (se / 1e4)[:, None]
        V = W * s * s
        w = W * 2 * s * 0.52e-4 + 1e-6
        q = np.mod(V - T * (N - T) + w, 2 * N)
        return (V >= 0) & ((q <= 2 * w) | (2 * w >= 0.5 * N))

    ok['f11'] = ok['f06'] & pair(np.rint(m[:, None] * N / 1000) + N, K['f11'] + 1010)
    ok['f15'] = pair((K['f04'] + 14.0)[:, None], K['f15'] + 1061)
    f.update(donors({c: ok[c] for c in ('f03', 'f06', 'f11', 'f12', 'f15')}, n, N))
    return pd.DataFrame(f).astype(np.float32)
