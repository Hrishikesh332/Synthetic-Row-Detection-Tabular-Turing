"""T25: ten number columns are summaries of one hidden table of days x 96 quarter-hour values (whole numbers >= 0): f01 largest daily total, f06 mean daily total (1 decimal), f05 first quartile of the daily totals / 96 (3 decimals), f07 third quartile (1 decimal),
  f04 number of different daily totals, f02 mean, f03 largest (2 decimals) and f10 a low quantile of the daily standard deviations (sample sd of the 96 values), f11 largest single value, f09 median of the daily maxima (steps of one half)
  so the fractions of f05 and f07 are quarters (100 % of the released real rows), all three quantile fractions depend on the same hidden number of days, and 17 inequalities hold (99.7 % of the real rows keep all of them)
feats(R, D): zeros, steps and the length scales of the processes are constants of the released real rows; everything else is fitted on R only.  No labels, no row order.
  a25_all sum of the evidence; a25_br number of broken inequalities, a25_bm largest relative break, a25_b1 .. a25_b5 broken inequalities per group (order of the totals, daily maxima, daily sds, totals against single values, mean and sd against the others)
  a25_f5, a25_f7 value is no quarter fraction; a25_fq log p(fractions of f05, f07, f09 together | size) / product of the single p
  a25_gp evidence of the processes (each column given all others, on log ratios), a25_gl the same with the local noise level a25_lv, a25_r_.. residual in predicted standard deviations and local level, a25_za mean |residual|, a25_zn number above 3, a25_zl mean log |residual|, a25_zm largest"""

import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import strmm

Z0 = dict(
    f01=(-0.782903171021521, 2.7483161497288725e-05),
    f02=(-1.0168231533231766, 7.19341852564339e-06),
    f03=(-0.8886198243855864, 2.9310638486658437e-05),
    f04=(-4.312066717742605, 0.022267741132213054),
    f05=(-0.9163366634296883, 1.1592186815205673e-05),
    f06=(-1.0075046082028138, 8.94763358872851e-06),
    f07=(-0.99397619485544, 7.2678528231069286e-06),
    f09=(-1.0880671311038614, 0.0007995779862839368),
    f10=(-0.7661349949360869, 9.97545915130223e-06),
    f11=(-0.9014925727473253, 0.0006414769363798479),
)
GP = {
    'me': [-0.13, 0.1, -0.44, 0.29, 0.36, 2.52, 0.41, 2.16, 2.6, 2.52, 0.82, -4.69],
    'mx': [-0.58, -0.2, -0.75, -0.32, 0.13, 2.92, 1.0, 1.37, 2.03, 2.24, 0.92, -1.83],
    'q3': [-0.4, 0.28, 0.12, 4.0, 0.75, 3.72, 0.59, 1.58, 2.0, 1.42, 1.14, -5.13],
    'q1': [0.66, 0.34, -0.18, 1.4, 1.38, 0.03, 2.97, 1.44, 1.04, -0.12, 1.75, -4.8],
    'sdm': [0.78, 0.52, 0.77, 0.27, 0.04, 0.1, 0.6, 1.05, 2.41, 2.78, 1.78, -2.62],
    'sdx': [0.34, 1.51, 1.0, 2.08, 0.43, 0.41, 0.03, 0.99, 1.12, 0.07, 1.24, -1.65],
    'sdl': [2.53, -0.38, -0.45, -1.3, 0.91, -0.44, 0.3, 0.37, 0.73, 0.7, 1.27, -1.75],
    'pk': [0.44, 0.93, 0.35, 1.68, -0.03, -0.2, 0.06, 0.33, 0.81, 2.14, 0.95, -1.63],
    'pm': [2.46, 0.51, 0.31, -0.84, -0.37, 0.63, 1.61, 0.96, 0.49, 1.99, 1.49, -3.01],
    'n': [1.63, 3.05, 0.76, 0.69, -0.21, 1.38, 3.17, 1.04, 2.71, -0.5, 1.51, -1.94],
}
OF = dict(mx=0.5, me=0.05, q3=0.25, q1=0.25, sdm=0.005, sdx=0.01, sdl=0.005, pk=0.5, pm=0.25)
SZ = list(OF)
NMAX = 800


def read(D):
    K = {c: np.rint((D[c].values.astype(float) - z) / u) for c, (z, u) in Z0.items()}
    return dict(
        mx=K['f01'],
        me=K['f06'] / 10,
        q3=K['f07'] / 10,
        q1=np.rint(K['f05'] * 48 / 125) / 4,
        sdm=K['f02'] / 1000,
        sdx=K['f03'] / 100,
        sdl=K['f10'] / 1000,
        pk=K['f11'],
        pm=K['f09'] / 2,
        n=K['f04'],
        K=K,
    )


def smax(T, M, m=96):
    """largest sample sd of m whole numbers from 0 to M with total T"""
    M = np.maximum(M, 1e-9)
    k = np.floor(T / M)
    r = T - k * M
    return np.sqrt(np.clip((k * M * M + r * r - T * T / m) / (m - 1), 0, None))


def slack(r):
    """inequalities a <= b + rounding: (group, a, b + rounding)"""
    q1, q3, me, mx, sdl, sdm, sdx, pk, pm, n = (r[k] for k in 'q1 q3 me mx sdl sdm sdx pk pm n'.split())
    return [
        (1, q1, q3 + 0.05),
        (1, q3, mx + 0.05),
        (1, me, mx + 0.05),
        (2, pm, pk + 0.01),
        (3, sdl, sdm + 0.0005),
        (3, sdm, sdx + 0.0055),
        (3, sdx, 0.5026 * pk + 0.0051),
        (4, mx, 100 * pk + 0.01),
        (4, q3, 96 * pk + 0.05),
        (4, q1, 96 * pm + 0.05),
        (4, me, 96 * pk + 0.05),
        (4, pk, mx + 0.01),
        (4, n, mx + 1.01),
        (5, 0.5 * q1 + 0.25 * q3 - 0.3, me),
        (5, me, 0.25 * q1 + 0.5 * q3 + 0.25 * mx + 0.3),
        (5, sdm, smax(np.minimum(me, 48 * pk), pk) + 0.02),
        (5, sdx, smax(np.minimum(mx, 48 * pk), pk) * 1.01 + 0.02),
    ]


def logs(r):
    L = {k: np.log(np.maximum(r[k], 0) + OF[k]) for k in SZ}
    L['n'] = r['n'] / 30.0
    return L


def design(L, y):
    o = [k for k in SZ if k != y]
    s = np.mean([L[k] for k in o], 0)
    X = [L[k] - s for k in o] + [s] + ([L['n']] if y != 'n' else [])
    T = L[y] - s if y != 'n' else L['n']
    return np.column_stack(X), T


def process(U, W, y, same):
    """residual of quantity y in predicted standard deviations: linear part and a process on the rest, on the log ratios to the size of the row (rows of the reference itself, same >= 0: without the row); second result: the same divided by the local noise level,
    a smoother (same kernel) of log |leave-one-out residual| of the reference rows; third: that level"""
    A, T = design(U, y)
    B, V = design(W, y)
    m, s = A.mean(0), A.std(0) + 1e-9
    A, B = (A - m) / s, np.clip((B - m) / s, -10, 10)
    O = np.column_stack([np.ones(len(A)), A])
    P = np.eye(O.shape[1])
    P[0, 0] = 0
    b = np.linalg.solve(O.T @ O + P, O.T @ T)
    t = T - O @ b
    v = V - np.column_stack([np.ones(len(B)), B]) @ b
    sd = t.std() + 1e-9
    t, v = t / sd, v / sd
    h = np.array(GP[y])
    w = np.exp(-h[:-2])
    s2, ns = np.exp(h[-2]), np.exp(h[-1])
    A = (A * w).astype(np.float32)
    B = (B * w).astype(np.float32)
    E = np.exp(-0.5 * np.maximum((A**2).sum(1)[:, None] + (A**2).sum(1) - 2 * A @ A.T, 0)).astype(np.float64)
    N = np.eye(len(A))
    L = cholesky(s2 * E + N * (ns + 1e-6), lower=True)
    I = solve_triangular(L, N, lower=True)
    a = I @ t
    c = I.T @ a
    z = c / np.sqrt((I**2).sum(0))
    e = np.log(np.abs(z) + 0.1)
    g = np.linalg.inv(0.3 * E + N)
    q = g @ (e - e.mean())
    lr = e - e.mean() - q / np.diag(g)
    u = np.median(np.abs(z)) / (np.median(np.abs(z) * np.exp(-lr)) + 1e-9)
    r, l = np.zeros(len(B)), np.zeros(len(B))
    I4, c4, q4 = I.astype(np.float32), c.astype(np.float32), q.astype(np.float32)
    for i in range(0, len(B), 3000):
        x = B[i : i + 3000]
        k = np.exp(-0.5 * np.maximum((x**2).sum(1)[:, None] + (A**2).sum(1) - 2 * x @ A.T, 0))
        f = strmm(np.float32(s2), I4, k.T, lower=1)
        r[i : i + 3000] = (v[i : i + 3000] - s2 * (k @ c4)) / np.sqrt(np.maximum(s2 - (f**2).sum(0), 0) + ns)
        l[i : i + 3000] = 0.3 * (k @ q4)
    o = same >= 0
    r[o], l[o] = z[same[o]], lr[same[o]]
    r = np.nan_to_num(r)
    return np.clip(r, -20, 20), np.clip(r * np.exp(-l) * u, -20, 20), l


def cells(r):
    return (
        np.rint(r['q1'] * 4).astype(np.int64) % 4,
        np.searchsorted([1, 4, 7, 9], np.rint(r['K']['f07']).astype(np.int64) % 10) % 4,
        np.rint(r['pm'] * 2).astype(np.int64) % 2,
        np.searchsorted([10.0, 1000.0], r['me']),
    )


def fractions(a, b):
    """log p(three fractions | size class) - sum of the log p of the single fractions, from the reference rows"""
    f = np.zeros((4, 4, 2, 3)) + 0.5 / 32
    np.add.at(f, a, 1.0)
    f /= f.sum((0, 1, 2), keepdims=True)
    p = f.sum((1, 2)), f.sum((0, 2)), f.sum((0, 1))
    return np.log(f[b]) - np.log(p[0][b[0], b[3]]) - np.log(p[1][b[1], b[3]]) - np.log(p[2][b[2], b[3]])


def feats(R, D):
    r, d = read(R), read(D)
    B = slack(d)
    br = {g: sum((a > b) * 1.0 for h, a, b in B if h == g) for g in (1, 2, 3, 4, 5)}
    bm = np.max(
        [np.where(a > b, np.log((np.maximum(a, 0) + 0.5) / (np.maximum(b, 0) + 0.5)), 0.0) for _, a, b in B],
        0,
    )
    nb = sum(br.values())
    f5 = (np.abs(np.rint(np.rint(d['K']['f05'] * 48 / 125) * 125 / 48) - d['K']['f05']) > 0) * 1.0
    f7 = np.isin(d['K']['f07'] % 10, (1, 4, 6, 9)) * 1.0
    fq = np.where((f5 > 0) | (f7 > 0), -1.0, fractions(cells(r), cells(d)))
    i = np.random.RandomState(0).permutation(np.where(r['mx'] > 0)[0])[:NMAX]
    key = {x.tobytes(): j for j, x in enumerate(np.ascontiguousarray(R.values[i].astype(np.float64)))}
    same = np.array(
        [key.get(x.tobytes(), -1) for x in np.ascontiguousarray(D[list(R.columns)].values.astype(np.float64))]
    )
    U, W = logs({k: v[i] for k, v in r.items() if k != 'K'}), logs(d)
    Z = {y: process(U, W, y, same) for y in GP}
    ev = lambda A: (np.log(4.0) - 2 * np.log1p(A**2 / 3) + 2 * np.log1p((A / 4) ** 2 / 3)).sum(1)
    A = np.abs(np.column_stack([z[0] for z in Z.values()]))
    gp = ev(A)
    lv = np.column_stack([z[2] for z in Z.values()]).mean(1)
    A = np.abs(np.column_stack([z[1] for z in Z.values()]))
    gl = ev(A)
    q = dict(
        all=fq - 6.0 * np.minimum(nb, 3) - 3.0 * f5 - 6.0 * f7 + 0.5 * gl,
        br=nb,
        bm=bm,
        **{f'b{g}': v for g, v in br.items()},
        f5=f5,
        f7=f7,
        fq=fq,
        gp=gp,
        gl=gl,
        lv=lv,
        **{'r_' + y: z[1] for y, z in Z.items()},
        za=np.minimum(A, 8).mean(1),
        zn=(A > 3).sum(1),
        zl=np.log(A + 0.05).mean(1),
        zm=A.max(1),
    )
    return pd.DataFrame({'a25_' + c: np.asarray(v, float) for c, v in q.items()}).astype(np.float32)
