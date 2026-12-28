"""T37: f18 and f20 are the two parts of a hidden total M = f18 + f20 (raw units) that is mostly a whole number: 78 % of the released real rows (26 % when f20 comes from another row; where f20 has fine decimals 90 % against 1 %)
  f01, f15 have two decimals, f15 <= f01 always, f16 <= M always; f17 is a mean of five such numbers (multiple of 0.002 in 84 %); f16, f18, f20 have many whole numbers and tenths
  the measures f04, f12, f13, f14 (no formula found) follow very closely from the others: a Gaussian process per column explains 95 - 99.8 % of the variance of f18, f04, f14, f13, f17, f12, f09, f16, f01, f15
feats(R, D): zeros, steps and the length scales are constants of the released real rows; fitted on R only: the chances of the decimals of M, the processes (at most 1,300 rows).  No labels, no row order.
  a37_all sum of the evidence; a37_M log p(decimals of M | decimals of f20, real) / p(.. | independent f18 and f20); a37_gM coarsest decimal grid of M (1 whole .. 6 finer than .01); a37_gr evidence of the decimals of the six columns against even decimals, a37_c5 f17 multiple of .002
  a37_la log(f01/f15) (< 0 impossible), a37_eq equal pairs among f01, f15, f17; a37_16 log(M/f16) (< 0 impossible), a37_20 log(f16/f20);  a37_gp evidence of the processes, a37_z.. residual of a column given all others in predicted standard deviations, a37_za mean |residual|, a37_zn number above 3"""

import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve_triangular

Z0 = dict(
    f01=(-0.12292568, 0.009150239),
    f15=(-0.10139636, 0.009217779),
    f17=(-0.12331257, 0.009159684),
    f16=(-1.6972465, 0.0299392848),
    f20=(-1.56071, 0.0567111423),
    f18=(-0.15488215, 0.000744733372),
    f09=(-0.5477061271256165, 0.0003984435040999522),
    f14=(-1.027625805179691, 2.2539095082745157e-05),
    f19=(-1.7180982930227395, 1.6921285197205187e-05),
    f08=(-3.6687899519577036, 0.00034544162746889026),
)
GP = dict(
    t13=(
        'lM l16 l20 la ll lc l04 l14 l12 ld t10 l19 t8'.split(),
        [0.6, 0.8, 1.1, 3.3, 1.8, 4.0, 1.0, 1.4, 4.0, 4.0, 4.0, 4.0, 4.0, 1.7, -4.2],
    ),
    l14=(
        'lM l16 l20 la ll lc l04 t13 l12 ld t10 l19 t8'.split(),
        [1.2, 2.5, 1.5, 2.3, 2.0, 2.0, 1.2, 0.7, 4.0, 4.0, 4.0, 4.0, 4.0, 3.0, -4.3],
    ),
    l04=(
        'lM l16 l20 la ll lc t13 l14 l12 ld t10 l19 t8 l18'.split(),
        [1.9, 3.8, 4.0, 2.2, 2.2, 1.9, 1.3, 1.5, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.2, -6.4],
    ),
    l18=(
        'l16 l20 la ll lc l04 t13 l14 l12 ld t10 l19 t8'.split(),
        [3.2, 1.8, 3.0, 2.4, 2.9, 1.3, 1.6, 1.8, 4.0, 4.0, 4.0, 4.0, 4.0, 1.9, -6.8],
    ),
    l16=(
        'lM l20 la ll lc l04 t13 l14 l12 ld t10 l19 t8'.split(),
        [1.2, 1.2, 1.6, 2.4, 1.8, 1.9, 0.1, 0.8, 4.0, 4.0, 4.0, 4.0, 4.0, 1.8, -4.0],
    ),
    l12=(
        'lM l16 l20 la ll lc l04 t13 l14 ld t10 l19 t8'.split(),
        [2.2, 3.2, 2.1, 2.1, 2.4, 2.3, 1.4, 3.3, 4.0, 0.5, 4.0, 3.9, 4.0, 1.4, -3.2],
    ),
    lc=(
        'lM l16 l20 la ll l04 t13 l14 l12 ld t10 l19 t8'.split(),
        [1.2, 2.6, 2.1, 0.9, 1.4, 0.7, 1.6, 0.4, 4.0, 4.0, 4.0, 3.6, 4.0, 1.2, -5.8],
    ),
    la=(
        'lM l16 l20 ll lc l04 t13 l14 l12 ld t10 l19 t8'.split(),
        [1.4, 3.0, 2.7, 2.5, 2.4, 1.4, 1.2, 1.5, 4.0, 4.0, 1.4, 4.0, 4.0, 4.3, -5.1],
    ),
    ll=(
        'lM l16 l20 la lc l04 t13 l14 l12 ld t10 l19 t8'.split(),
        [0.6, 2.1, 2.4, 0.8, 1.4, 0.7, 1.4, 1.3, 3.7, 3.8, 4.0, 4.0, 4.0, 2.7, -4.1],
    ),
    ld=(
        'lM l16 l20 la ll lc l04 t13 l14 l12 t10 l19 t8'.split(),
        [2.4, 3.4, 2.2, 2.7, 2.7, 3.0, 1.5, 3.7, 4.0, 0.9, 0.9, 2.8, 4.0, 1.5, -3.5],
    ),
)
NMAX = 1300


def read(D):
    V = {c: (D[c].values.astype(float) - z) / u for c, (z, u) in Z0.items()}
    V.update({c: D[c].values.astype(float) for c in ('f04', 'f10', 'f12', 'f13')})
    return V


def trans(V):
    lg = lambda v, e: np.log(np.maximum(v, e))
    return dict(
        lM=lg(V['f18'] + V['f20'], 1),
        l18=lg(V['f18'], 0.2),
        l16=lg(V['f16'], 0.3),
        l20=lg(V['f20'] + 0.3, 0.2),
        la=lg(V['f01'], 0.5),
        ll=lg(V['f15'], 0.5),
        lc=lg(V['f17'], 0.5),
        l04=lg(V['f04'] + 0.1035, 5e-4),
        t13=V['f13'],
        l14=lg(V['f14'] / 1e4 + 1.5, 0.5),
        l12=lg(V['f12'] + 0.4855, 5e-4),
        ld=lg(V['f09'] + 3.0, 1),
        t10=np.arcsinh((V['f10'] - 0.0214) * 60),
        l19=lg(V['f19'] / 1e4 + 1.0, 0.3),
        t8=V['f08'] / 4000.0,
    )


def level(v, e):
    """coarsest decimal grid: 1 = whole, 2 .5, 3 .1, 4 .05, 5 .01, 6 finer"""
    o = np.full(len(v), 6)
    for j, d in ((5, 100), (4, 20), (3, 10), (2, 2), (1, 1)):
        o[np.abs(v - np.rint(v * d) / d) <= np.minimum(e, 0.2 / d)] = j
    return o


def grids(V):
    E = np.maximum(2e-3, V['f18'] * 2e-6)
    e = np.full(len(E), 1e-3)
    return dict(
        M=level(V['f18'] + V['f20'], E),
        f20=level(V['f20'], e),
        f18=level(V['f18'], E),
        f16=level(V['f16'], e),
        f01=level(V['f01'], e),
        f15=level(V['f15'], e),
    )


def process(U, W, y, spec, same):
    """U, W: transformed reference and scored rows; residual of column y in predicted standard deviations (rows of the reference itself, same >= 0: without the row)"""
    F, h = spec
    h = np.array(h)
    w = np.exp(-h[:-2])
    s2, ns = np.exp(h[-2]), np.exp(h[-1])
    A = np.column_stack([U[k] for k in F])
    m, s = A.mean(0), A.std(0) + 1e-9
    A = ((A - m) / s * w).astype(np.float32)
    B = (np.clip((np.column_stack([W[k] for k in F]) - m) / s, -12, 12) * w).astype(np.float32)
    t = U[y]
    mu, sd = t.mean(), t.std() + 1e-9
    t = (t - mu) / sd
    K = s2 * np.exp(-0.5 * np.maximum((A**2).sum(1)[:, None] + (A**2).sum(1) - 2 * A @ A.T, 0)).astype(
        np.float64
    )
    K[np.diag_indices(len(A))] = s2 + ns + 1e-6
    L = cholesky(K, lower=True)
    a = solve_triangular(L, t, lower=True)
    r = np.zeros(len(B))
    L4 = L.astype(np.float32)
    for i in range(0, len(B), 3000):
        b = B[i : i + 3000]
        k = s2 * np.exp(-0.5 * np.maximum((b**2).sum(1)[:, None] + (A**2).sum(1) - 2 * b @ A.T, 0))
        q = solve_triangular(L4, k.T, lower=True, check_finite=False)
        v = np.maximum(s2 - (q**2).sum(0), 0) + ns
        r[i : i + 3000] = ((W[y][i : i + 3000] - mu) / sd - q.T @ a) / np.sqrt(v)
    if (same >= 0).any():
        I = solve_triangular(L, np.eye(len(A)), lower=True)
        g = (I**2).sum(0)
        z = solve_triangular(L.T, a, lower=False) / np.sqrt(g)
        r[same >= 0] = z[same[same >= 0]]
    return np.clip(r, -20, 20)


def feats(R, D):
    VR, V = read(R), read(D)
    gR, g = grids(VR), grids(V)
    rng = np.random.RandomState(0)
    f = {}
    n = len(R)
    C = np.full((7, 7), 0.02)
    I = C.copy()
    np.add.at(C, (gR['f20'], gR['M']), 1)
    q = np.maximum(2e-3, VR['f18'] * 2e-6)
    for _ in range(20):
        p = rng.permutation(n)
        np.add.at(I, (gR['f20'][p], level(VR['f18'] + VR['f20'][p], q)), 1 / 20)
    C = (C + 1.5 * C.sum(0) / C.sum()) / (C.sum(1, keepdims=True) + 1.5)
    I = (I + 1.5 * I.sum(0) / I.sum()) / (I.sum(1, keepdims=True) + 1.5)
    eM = np.clip(np.log(C / I)[g['f20'], g['M']], -6, 6)
    gr = 0.0
    for c in ('f20', 'f18', 'f16', 'f01', 'f15'):
        p = (np.bincount(gR[c], minlength=7) + 0.5) / (n + 3)
        u = np.array([1.0, 0.01, 0.01, 0.08, 0.1, 0.8, 1.0])
        gr = gr + np.log(p / u)[g[c]]
    c5 = np.abs(V['f17'] * 500 - np.rint(V['f17'] * 500)) < 0.05
    lr = lambda a, b: np.log(np.maximum(a, 1e-3) / np.maximum(b, 1e-3))
    la, l16, l20 = lr(V['f01'], V['f15']), lr(V['f18'] + V['f20'], V['f16']), lr(V['f16'], V['f20'])
    t = lambda a, b: np.abs(V[a] - V[b]) < 2e-3
    i = rng.permutation(n)[:NMAX]
    key = {x.tobytes(): j for j, x in enumerate(np.ascontiguousarray(R.values[i].astype(np.float64)))}
    same = np.array(
        [key.get(x.tobytes(), -1) for x in np.ascontiguousarray(D[list(R.columns)].values.astype(np.float64))]
    )
    U, W = trans(VR), trans(V)
    U = {k: v[i] for k, v in U.items()}
    U = {k: np.clip(v, *np.quantile(v, [0.001, 0.999])) for k, v in U.items()}
    z = {y: process(U, W, y, GP[y], same) for y in GP}
    A = np.abs(np.column_stack(list(z.values())))
    ev = np.log(5.0) - 2 * np.log1p(A**2 / 3) + 2 * np.log1p((A / 5) ** 2 / 3)
    gp = ev.sum(1)
    f['all'] = (
        eM
        + np.clip(gr, -12, 3) * 0.3
        + np.where(la < -2e-4, -6.0, 0.0)
        + np.where(l16 < -1e-4, -6.0, 0.0)
        + gp * 0.5
    )
    f['M'], f['gM'], f['gr'], f['c5'], f['la'], f['eq'], f['16'], f['20'], f['gp'] = (
        eM,
        g['M'],
        np.clip(gr, -20, 8),
        c5,
        np.clip(la, -3, 3),
        t('f01', 'f15') * 1.0 + t('f01', 'f17') + t('f15', 'f17'),
        np.clip(l16, -3, 4),
        np.clip(l20, -4, 6),
        gp,
    )
    for y in z:
        f['z' + y] = z[y]
    f['za'], f['zn'] = np.minimum(A, 8).mean(1), (A > 3).sum(1)
    return pd.DataFrame({'a37_' + c: np.asarray(v, float) for c, v in f.items()}).astype(np.float32)
