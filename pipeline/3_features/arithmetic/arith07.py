"""T07: number columns = whole-number summaries of a hidden list of f09 + 191 days: f08 = number of days of one kind (all of them in 84 % of the released real rows, never more), f19 <= f08 + 1, three quantiles f17 <= f10 <= f18 of one quantity, f05 <= f04 and f15 <= f16
  (100 % of the real rows), f18 <= 10 f07 + 5, f11 <= 2 f20 + 2, f01 <= 2 f11 + 2, f01 <= f20 + 1, f06 <= f04 + 1 (99.9 - 100 %); in 5 % of the rows f17, f10 and f18 are all multiples of ten (resolution of the source), .1 % expected by chance; f14 has 4 decimals, no exact formula
feats(R, D): zeros, steps and the length scales of the processes are constants of the released real rows; everything else is fitted on R only.  No labels, no row order.
  a07_all sum of the evidence; a07_br number of broken inequalities, a07_bm largest relative break, a07_b1 quantiles, a07_b2 f05/f04 and f15/f16, a07_b3 day counts, a07_b4 the others
  a07_eq f08 = number of days, a07_e8 days missing in f08, a07_e19 f19 = f08, a07_t log p(pattern of multiples of ten in f17, f10, f18) / product of the single p, a07_t3 number of them
  a07_gp evidence of the processes (each column given all others, on log ratios), a07_gl the same with the local noise level a07_lv, a07_r_.. residual in predicted standard deviations and local level, a07_za mean |residual|, a07_zn number above 3, a07_zl mean log |residual|, a07_zm largest"""

import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import strmm

Z0 = {
    'f01': (-0.8853771316402628, 0.006415310086913678),
    'f02': (-0.9437789779732485, 0.006719323163140063),
    'f04': (-1.0314621012555218, 0.0008671655992095425),
    'f05': (-0.8653888967229318, 0.0014377096436324695),
    'f06': (-0.9689382227621202, 0.004345280994477062),
    'f07': (-1.1579232866827214, 0.007512206548086596),
    'f08': (-5.999472874985763, 0.02955498282590886),
    'f09': (-3.66371348508539, 0.17285384802873902),
    'f10': (-0.8041694192486366, 0.0018611078228848168),
    'f11': (-0.8429259296282952, 0.002681500479951931),
    'f12': (-0.7537242731196739, 0.00130199730668987),
    'f13': (-0.7543421875595158, 0.0011761716838002685),
    'f15': (-0.8083672838237203, 0.002905292939547466),
    'f16': (-0.7976357205302801, 0.0024490598327393106),
    'f17': (-0.5551035779796065, 0.002484598264194885),
    'f18': (-1.0873421657503644, 0.001576422784144028),
    'f19': (-4.783783202100963, 0.024696014843422164),
    'f20': (-0.7805180199898828, 0.0012366967180414707),
    'f14': (-0.07346964800336027, 3.4085497007048398e-06),
}
GP = {
    'f07': [
        2.12,
        1.98,
        1.99,
        1.74,
        1.75,
        2.07,
        3.67,
        1.03,
        1.53,
        4.0,
        1.39,
        2.66,
        1.29,
        0.5,
        1.3,
        2.3,
        3.43,
        0.86,
        4.0,
        2.14,
        -3.1,
    ],
    'f18': [
        1.47,
        2.08,
        4.0,
        4.0,
        1.62,
        1.82,
        4.0,
        1.04,
        1.83,
        3.17,
        0.32,
        0.86,
        3.15,
        0.34,
        1.78,
        1.94,
        0.88,
        0.49,
        3.08,
        1.66,
        -3.75,
    ],
    'f15': [
        1.16,
        1.09,
        0.53,
        0.25,
        1.07,
        3.22,
        1.72,
        1.7,
        1.47,
        2.16,
        2.73,
        4.0,
        2.44,
        3.17,
        4.0,
        1.84,
        3.8,
        2.76,
        4.0,
        2.87,
        -2.36,
    ],
    'f16': [
        2.33,
        4.0,
        1.08,
        1.55,
        2.5,
        1.89,
        2.55,
        2.71,
        0.91,
        1.69,
        3.25,
        1.97,
        3.57,
        3.88,
        4.0,
        3.11,
        4.0,
        4.0,
        4.0,
        3.08,
        -1.08,
    ],
    'f12': [
        1.78,
        1.03,
        1.49,
        1.98,
        0.98,
        2.98,
        1.3,
        1.25,
        0.5,
        1.73,
        3.17,
        3.71,
        2.73,
        2.64,
        4.0,
        1.77,
        2.68,
        4.0,
        4.0,
        2.52,
        -2.57,
    ],
    'f06': [
        1.9,
        3.91,
        2.31,
        2.21,
        0.9,
        0.91,
        3.99,
        1.74,
        0.59,
        0.97,
        0.81,
        2.07,
        2.23,
        1.37,
        2.1,
        3.8,
        4.0,
        3.66,
        4.0,
        2.58,
        -3.04,
    ],
    'f04': [
        0.86,
        1.24,
        1.93,
        0.67,
        0.67,
        3.98,
        1.44,
        1.63,
        3.15,
        1.82,
        1.65,
        4.0,
        0.82,
        1.22,
        2.7,
        2.52,
        3.04,
        4.0,
        4.0,
        1.87,
        -2.51,
    ],
    'f05': [
        0.75,
        1.33,
        4.0,
        1.39,
        1.01,
        2.77,
        3.11,
        1.96,
        1.65,
        2.17,
        1.07,
        0.09,
        -0.04,
        1.14,
        1.75,
        0.06,
        4.0,
        4.0,
        4.0,
        1.42,
        -3.13,
    ],
    'f02': [
        2.03,
        2.56,
        1.31,
        2.88,
        1.99,
        1.9,
        0.7,
        1.59,
        0.24,
        0.9,
        0.94,
        1.25,
        3.33,
        1.28,
        2.6,
        1.94,
        2.97,
        1.22,
        4.0,
        2.06,
        -2.11,
    ],
    'f01': [
        2.8,
        1.87,
        2.08,
        2.27,
        2.01,
        2.51,
        0.58,
        4.0,
        0.6,
        2.55,
        3.31,
        -0.56,
        3.51,
        4.0,
        1.22,
        1.63,
        3.02,
        3.65,
        4.0,
        2.01,
        -2.14,
    ],
    'f11': [
        3.7,
        3.53,
        2.68,
        1.35,
        1.19,
        3.7,
        0.85,
        1.46,
        0.46,
        0.47,
        1.45,
        2.21,
        0.94,
        3.86,
        2.87,
        2.18,
        3.99,
        3.77,
        4.0,
        1.73,
        -0.92,
    ],
    'f20': [
        3.48,
        0.41,
        2.83,
        1.83,
        0.8,
        0.93,
        1.71,
        1.23,
        0.53,
        0.43,
        1.17,
        2.88,
        0.28,
        3.72,
        1.51,
        1.71,
        4.0,
        4.0,
        3.37,
        1.15,
        -1.22,
    ],
    'f13': [
        -0.03,
        -0.44,
        1.79,
        1.93,
        0.44,
        4.0,
        3.65,
        1.74,
        1.77,
        4.0,
        2.15,
        2.72,
        3.27,
        1.49,
        2.88,
        1.19,
        3.82,
        1.53,
        4.0,
        2.26,
        -2.64,
    ],
    'f10': [
        0.62,
        -0.16,
        1.38,
        2.56,
        2.98,
        3.33,
        2.85,
        0.65,
        -0.28,
        1.34,
        -0.14,
        2.67,
        -0.29,
        0.4,
        1.27,
        -0.2,
        2.48,
        1.39,
        4.0,
        0.68,
        -1.91,
    ],
    'f17': [
        3.21,
        0.44,
        1.18,
        1.14,
        1.85,
        3.16,
        -0.39,
        0.26,
        3.31,
        2.47,
        1.82,
        2.13,
        0.17,
        2.73,
        2.17,
        -0.13,
        0.96,
        3.65,
        4.0,
        0.35,
        -1.03,
    ],
    'a19': [
        1.62,
        3.25,
        2.26,
        3.98,
        2.27,
        4.0,
        2.62,
        3.76,
        3.76,
        4.0,
        3.29,
        3.75,
        1.73,
        1.88,
        1.52,
        1.11,
        0.15,
        3.63,
        4.0,
        1.72,
        -0.65,
    ],
    'f14': [
        0.94,
        3.68,
        1.19,
        2.93,
        1.91,
        2.24,
        3.7,
        1.16,
        0.01,
        3.53,
        3.82,
        2.02,
        4.0,
        -0.3,
        -0.02,
        3.87,
        1.68,
        4.0,
        4.0,
        2.28,
        -2.56,
    ],
}
SZ = ['f04', 'f05', 'f15', 'f16', 'f12', 'f13', 'f01', 'f02', 'f06', 'f11', 'f20', 'f07', 'f17', 'f10', 'f18']
CN = ['a8', 'a19', 'f14', 'f09']
NMAX = 800


def read(D):
    return {c: np.rint((D[c].values.astype(float) - z) / u) for c, (z, u) in Z0.items()}


def slack(V):
    """inequalities a <= b: (group, a, b)"""
    n = V['f09'] + 191
    return [
        (1, V['f17'], V['f10']),
        (1, V['f10'], V['f18']),
        (2, V['f05'], V['f04']),
        (2, V['f15'], V['f16']),
        (3, V['f08'], n),
        (3, V['f19'], V['f08'] + 1),
        (4, V['f18'], 10 * V['f07'] + 5),
        (4, V['f11'], 2 * V['f20'] + 2),
        (4, V['f01'], 2 * V['f11'] + 2),
        (4, V['f01'], V['f20'] + 1),
        (4, V['f06'], V['f04'] + 1),
    ]


def logs(V):
    L = {k: np.log(np.maximum(V[k], 0) + 0.5) for k in SZ}
    n = V['f09'] + 191
    L['a8'] = np.log(np.clip(n - V['f08'], 0, None) + 0.7)
    L['a19'] = np.log(np.clip(V['f08'] - V['f19'], -1, None) + 1.7)
    L['f14'] = np.log(np.maximum(V['f14'], 0) + 300.0)
    L['f09'] = V['f09'] / 10.0
    return L


def design(L, y):
    o = [k for k in SZ if k != y]
    s = np.mean([L[k] for k in o], 0)
    X = [L[k] - s for k in o] + [s] + [L[k] for k in CN if k != y]
    T = L[y] - s if y in SZ else L[y]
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


def tens(V):
    return tuple(((V[c] >= 10) * (1 + (V[c] % 10 == 0))).astype(np.int64) for c in ('f17', 'f10', 'f18'))


def pattern(a, b):
    f = np.zeros((3, 3, 3)) + 0.02
    np.add.at(f, a, 1.0)
    f /= f.sum()
    s = f.sum((1, 2)), f.sum((0, 2)), f.sum((0, 1))
    u = np.zeros((2, 2, 2)) + 0.02
    g = lambda t: tuple((x > 0) * 1 for x in t)
    np.add.at(u, g(a), 1.0)
    u /= u.sum()
    q = [np.array([x[0], x[1] / (x[1] + x[2]), x[2] / (x[1] + x[2])]) for x in s]
    e = np.log(f[b]) - np.log(u[g(b)])
    for x, t in zip(q, b):
        e = e - np.where(t > 0, np.log(x[t]), 0.0)
    return e


def feats(R, D):
    r, d = read(R), read(D)
    B = slack(d)
    br = {g: sum((a > b) * 1.0 for h, a, b in B if h == g) for g in (1, 2, 3, 4)}
    bm = np.max(
        [np.where(a > b, np.log((np.maximum(a, 0) + 0.5) / (np.maximum(b, 0) + 0.5)), 0.0) for _, a, b in B],
        0,
    )
    nb = sum(br.values())
    t = pattern(tens(r), tens(d))
    n = d['f09'] + 191
    i = np.random.RandomState(0).permutation(len(R))[:NMAX]
    key = {x.tobytes(): j for j, x in enumerate(np.ascontiguousarray(R.values[i].astype(np.float64)))}
    same = np.array(
        [key.get(x.tobytes(), -1) for x in np.ascontiguousarray(D[list(R.columns)].values.astype(np.float64))]
    )
    U, W = logs({k: v[i] for k, v in r.items()}), logs(d)
    Z = {y: process(U, W, y, same) for y in GP}
    ev = lambda A: (np.log(4.0) - 2 * np.log1p(A**2 / 3) + 2 * np.log1p((A / 4) ** 2 / 3)).sum(1)
    A = np.abs(np.column_stack([z[0] for z in Z.values()]))
    gp = ev(A)
    lv = np.column_stack([z[2] for z in Z.values()]).mean(1)
    A = np.abs(np.column_stack([z[1] for z in Z.values()]))
    gl = ev(A)
    q = dict(
        all=t - 6.0 * np.minimum(nb, 3) + 0.5 * gl,
        br=nb,
        bm=bm,
        **{f'b{g}': v for g, v in br.items()},
        eq=d['f08'] == n,
        e8=np.clip(n - d['f08'], -50, 250),
        e19=d['f19'] == d['f08'],
        t=t,
        t3=sum((x == 2) * 1.0 for x in tens(d)),
        gp=gp,
        gl=gl,
        lv=lv,
        **{'r_' + y: z[1] for y, z in Z.items()},
        za=np.minimum(A, 8).mean(1),
        zn=(A > 3).sum(1),
        zl=np.log(A + 0.05).mean(1),
        zm=A.max(1),
    )
    return pd.DataFrame({'a07_' + c: np.asarray(v, float) for c, v in q.items()}).astype(np.float32)
