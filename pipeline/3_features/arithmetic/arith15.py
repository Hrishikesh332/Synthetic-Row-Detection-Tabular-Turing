"""T15: no exact arithmetic between the columns, but regularities that belong to the row: f17 + 1 and f20 + 1 (raw units) are multiples of five in 92 % / 79 % of the released real rows of one level of f05 and in about 30 % of the others (chance 20 %);
  f08 (hundredths, raw = code + 30) is a whole number in 32 % of the rows, more often where f05 is another level and f14, f15, f18 are zero; f17 <= f20 always, equal in 10 % (0 - 37 % depending on f05)
  f01 and f19 together are a key: 394 released real rows with two known levels have 394 different pairs (97 repeats expected by chance), so a row whose pair is already among the reference rows is a copy
  f16, f17, f20, f06, f08, f10, f03 follow closely from the others (a Gaussian process per column explains 92 - 99 % of the variance)
feats(R, D): zeros, steps and the length scales are constants of the released real rows; fitted on R only: the logistic models of the flags, the level means, the processes (at most 1,300 rows).  No labels, no row order.
  a15_all sum of the evidence; a15_fl evidence of the flags: sum of log p(flag | f05, the other flags, the size columns) / p(flag); a15_f.. the single terms, a15_p.. the predicted chance of a flag; a15_o f17 <= f20 broken; a15_k pair (f01, f19) already in the reference (-1), new pair (1), a rare level (0); a15_n5 number of multiples of five
  a15_gp evidence of the processes, a15_z.. residual of a column given all others in predicted standard deviations, a15_za mean |residual|, a15_zn number above 3, a15_zl mean log |residual|"""

import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve_triangular

Z0 = dict(
    f03=(-0.9427929674916358, 0.0011752749151879725),
    f04=(-13.35605890499799, 0.00024346360373797132),
    f06=(-1.3431117655139928, 0.0015560699180357023),
    f08=(-1.3022655638155438, 0.009532828169878913),
    f09=(-1.158812077096782, 0.006048476287961768),
    f10=(-1.3806140401600098, 0.0033901091280401073),
    f11=(-10.233360624681545, 0.00032192688848248723),
    f12=(-0.9579908282854336, 0.0007823935041258313),
    f13=(-0.8909957473982477, 0.0007935117827852687),
    f14=(-0.46514874403720435, 0.005901320729310539),
    f15=(-0.6745658151070388, 0.003429248839530701),
    f16=(-1.5312596971828534, 0.012393474402444905),
    f17=(-1.6039004260821148, 0.012768161769734237),
    f18=(-0.7933326571798719, 0.0019558302114093366),
    f20=(-1.7210886580619618, 0.012727150481243758),
    f21=(-2.5236543779173957, 0.0009191631325847872),
)
GP = dict(
    f16=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f13 f14 f15 f17 f18 f20 f21 f01f04 f02f04 f05f04 f07f04 f19f04'.split(),
        [
            2.1,
            4.0,
            1.5,
            4.0,
            3.6,
            4.0,
            4.0,
            2.9,
            2.7,
            4.0,
            2.0,
            1.9,
            2.9,
            2.0,
            2.7,
            4.0,
            3.7,
            4.0,
            4.0,
            4.0,
            0.9,
            -4.6,
        ],
    ),
    f17=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f13 f14 f15 f16 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            3.2,
            4.0,
            2.0,
            4.0,
            3.5,
            4.0,
            4.0,
            3.0,
            3.2,
            4.0,
            4.0,
            2.0,
            2.7,
            1.6,
            4.0,
            2.6,
            4.0,
            2.7,
            4.0,
            2.1,
            2.2,
            4.0,
            4.0,
            4.0,
            3.9,
            0.2,
            -5.1,
        ],
    ),
    f20=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f13 f14 f15 f16 f17 f18 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            2.2,
            4.0,
            3.0,
            4.0,
            4.0,
            3.0,
            4.0,
            4.0,
            2.0,
            3.7,
            4.0,
            1.1,
            1.1,
            2.2,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            3.0,
            0.1,
            -4.9,
        ],
    ),
    f06=(
        'f03 f04 f08 f09 f10 f11 f12 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            2.6,
            4.0,
            3.8,
            2.9,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            1.0,
            1.3,
            4.0,
            1.6,
            2.7,
            4.0,
            2.6,
            3.1,
            2.7,
            1.8,
            1.6,
            4.0,
            4.0,
            1.8,
            4.0,
            0.3,
            -4.0,
        ],
    ),
    f08=(
        'f03 f04 f06 f09 f10 f11 f12 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            0.5,
            3.1,
            1.8,
            2.2,
            0.8,
            4.0,
            3.9,
            4.0,
            4.0,
            3.7,
            4.0,
            3.9,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            3.8,
            4.0,
            4.0,
            4.0,
            4.0,
            3.9,
            4.0,
            4.0,
            -0.1,
            -2.7,
        ],
    ),
    f10=(
        'f03 f04 f06 f08 f09 f11 f12 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            0.1,
            4.0,
            3.6,
            0.1,
            2.5,
            4.0,
            4.0,
            3.4,
            3.7,
            1.9,
            3.8,
            1.9,
            2.1,
            2.9,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            3.6,
            4.0,
            3.2,
            4.0,
            4.0,
            -0.1,
            -2.8,
        ],
    ),
    f03=(
        'f04 f06 f08 f09 f10 f11 f12 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            4.0,
            2.9,
            2.1,
            2.4,
            1.5,
            3.4,
            1.6,
            1.8,
            2.0,
            1.6,
            1.6,
            2.6,
            1.4,
            1.6,
            4.0,
            4.0,
            4.0,
            4.0,
            3.5,
            1.5,
            2.4,
            4.0,
            4.0,
            3.3,
            4.0,
            0.9,
            -2.8,
        ],
    ),
    f13=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            1.3,
            3.6,
            3.8,
            3.1,
            2.2,
            2.5,
            2.1,
            1.1,
            1.2,
            1.6,
            1.8,
            3.2,
            0.9,
            1.8,
            4.0,
            3.7,
            4.0,
            4.0,
            4.0,
            1.1,
            3.7,
            4.0,
            4.0,
            2.5,
            4.0,
            1.4,
            -2.1,
        ],
    ),
    f15=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f13 f14 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            1.4,
            4.0,
            2.1,
            4.0,
            2.0,
            3.6,
            4.0,
            2.5,
            2.0,
            3.9,
            1.2,
            1.5,
            4.0,
            2.0,
            3.2,
            4.0,
            4.0,
            4.0,
            3.8,
            1.6,
            3.1,
            4.0,
            4.0,
            4.0,
            3.7,
            2.1,
            -1.2,
        ],
    ),
    f09=(
        'f03 f04 f06 f08 f10 f11 f12 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            1.1,
            3.4,
            3.6,
            2.0,
            1.4,
            2.7,
            1.9,
            1.3,
            4.0,
            1.8,
            3.0,
            4.0,
            1.1,
            4.0,
            3.1,
            2.5,
            3.6,
            4.0,
            4.0,
            1.6,
            2.6,
            2.9,
            4.0,
            1.7,
            1.9,
            0.9,
            -1.1,
        ],
    ),
    f12=(
        'f03 f04 f06 f08 f09 f10 f11 f13 f14 f15 f16 f17 f18 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            1.4,
            3.4,
            3.7,
            2.6,
            1.7,
            4.0,
            3.2,
            1.3,
            3.1,
            2.5,
            1.9,
            2.5,
            1.6,
            2.0,
            4.0,
            3.2,
            4.0,
            4.0,
            4.0,
            1.6,
            4.0,
            4.0,
            4.0,
            4.0,
            2.0,
            1.4,
            -1.0,
        ],
    ),
    f18=(
        'f03 f04 f06 f08 f09 f10 f11 f12 f13 f14 f15 f16 f17 f20 f21 f01f16 f01f04 f02f16 f02f04 f05f16 f05f04 f07f16 f07f04 f19f16 f19f04'.split(),
        [
            0.8,
            4.0,
            3.0,
            2.9,
            1.1,
            2.0,
            1.3,
            1.8,
            1.0,
            1.3,
            1.8,
            2.8,
            2.0,
            1.6,
            4.0,
            3.0,
            3.9,
            2.7,
            0.7,
            0.4,
            0.9,
            3.7,
            3.1,
            2.1,
            1.5,
            0.3,
            -1.4,
        ],
    ),
)
CATS = ('f01', 'f02', 'f05', 'f07', 'f19')
OFF = dict(
    f08=30, f09=3, f10=10, f14=1, f15=3, f16=2, f17=1, f18=5, f20=1, f03=10, f06=10, f12=20, f13=20, f21=20
)
MID = dict(f04=54925.0, f11=31720.0)
NMAX = 1300


def read(D):
    return {c: (D[c].values.astype(float) - z) / u for c, (z, u) in Z0.items()}


def trans(V):
    return {
        c: np.arcsinh((v - MID[c]) / 60.0) if c in MID else np.log(np.maximum(v + OFF[c], 0.5))
        for c, v in V.items()
    }


def flags(V):
    r = lambda x, m, a=0: np.abs((x + a) / m - np.rint((x + a) / m)) * m < 0.02
    return dict(
        m17=r(V['f17'], 5, 1),
        m20=r(V['f20'], 5, 1),
        eq=np.abs(V['f17'] - V['f20']) < 0.02,
        w8=r(V['f08'], 100, 30),
        z14=np.abs(V['f14']) < 0.02,
        z15=np.abs(V['f15']) < 0.02,
        z18=np.abs(V['f18']) < 0.02,
    )


def logit(X, y, l=2.0):
    """ridge logistic regression by Newton steps; first column = constant without penalty"""
    b = np.zeros(X.shape[1])
    m = y.mean()
    b[0] = np.log((m + 0.01) / (1.01 - m))
    P = np.full(len(b), l)
    P[0] = 1e-6
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        s = np.linalg.solve((X.T * (p * (1 - p) + 1e-6)) @ X + np.diag(P), X.T @ (y - p) - P * b)
        b = b + s
        if np.abs(s).max() < 1e-4:
            break
    return b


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


def pair(R, D, a, b):
    """columns a and b together are a key of the real rows: -1 = pair of two known levels that a reference row has already (a copy), 1 = new pair, 0 = the level of the rare values (the most common one) in a or b; the row itself does not count when it is part of the reference"""
    r1, r2, q1, q2 = (X[c].values.astype(np.int64) for X in (R, D) for c in (a, b))
    m1, m2 = np.bincount(r1 - min(r1.min(), 0)).argmax() + min(r1.min(), 0), np.bincount(
        r2 - min(r2.min(), 0)
    ).argmax() + min(r2.min(), 0)
    S = {}
    for i in np.where((r1 != m1) & (r2 != m2))[0]:
        S.setdefault((r1[i], r2[i]), []).append(i)
    o = ((q1 != m1) & (q2 != m2)) * 1.0
    XR, XD = R.values.astype(np.float32), D[list(R.columns)].values.astype(np.float32)
    for j in np.where(o > 0)[0]:
        l = S.get((q1[j], q2[j]))
        if l and any(not np.array_equal(XR[i], XD[j], equal_nan=True) for i in l):
            o[j] = -1.0
    return o


def feats(R, D):
    VR, V = read(R), read(D)
    U, W = trans(VR), trans(V)
    n = len(R)
    rng = np.random.RandomState(0)
    f = {}
    lim = {k: np.quantile(v, [0.001, 0.999]) for k, v in U.items()}
    U = {k: np.clip(v, *lim[k]) for k, v in U.items()}
    for c in CATS:
        a = R[c].values.astype(int)
        b = D[c].values.astype(int)
        m = max(a.max(), b.max()) + 1
        k = np.bincount(a, minlength=m)
        for q in ('f16', 'f04'):
            M = (np.bincount(a, U[q], minlength=m) + 5 * U[q].mean()) / (k + 5)
            U[c + q], W[c + q] = M[a], M[b]
    fR, fD = flags(VR), flags(V)
    a, b = R['f05'].values.astype(int), D['f05'].values.astype(int)
    L = [l for l in np.unique(a) if (a == l).sum() >= 15]
    H = [l for l in L if (a == l).sum() >= 40 and fR['m17'][a == l].mean() > 0.6]
    S = ('f03', 'f08', 'f09', 'f10', 'f12', 'f13', 'f14', 'f15', 'f16', 'f18', 'f21')
    mu = {k: (U[k].mean(), U[k].std() + 1e-9) for k in S + ('f01f16', 'f07f16')}
    ev = {}

    def design(F, Q, c, y):
        return np.column_stack(
            [np.ones(len(c))]
            + [c == l for l in L]
            + [F[k] * 1.0 for k in F if k != y]
            + [
                np.clip((Q[k] - m) / s, -4, 4)
                for k, (m, s) in mu.items()
                if not (y == 'w8' and k == 'f08') and not (y == 'z' + k[1:])
            ]
            + [(c == l) * F[k] for l in L for k in ('m17', 'm20') if k != y]
            + [
                (c == l) * np.clip((Q[k] - mu[k][0]) / mu[k][1], -4, 4)
                for l in H
                for k in S
                if not (y == 'w8' and k == 'f08') and y != 'z' + k[1:]
            ]
        )

    for y in fR:
        t = fR[y] * 1.0
        p0 = (t.sum() + 0.5) / (n + 1)
        p = np.clip(
            1 / (1 + np.exp(-np.clip(design(fD, W, b, y) @ logit(design(fR, U, a, y), t), -30, 30))),
            0.004,
            0.996,
        )
        ev[y] = np.where(fD[y], np.log(p / p0), np.log((1 - p) / (1 - p0)))
        f['p' + y] = p
    fl = sum(ev.values())
    o = V['f17'] > V['f20'] + 0.02
    k = pair(R, D, 'f01', 'f19')
    i = rng.permutation(n)[:NMAX]
    key = {x.tobytes(): j for j, x in enumerate(np.ascontiguousarray(R.values[i].astype(np.float64)))}
    same = np.array(
        [key.get(x.tobytes(), -1) for x in np.ascontiguousarray(D[list(R.columns)].values.astype(np.float64))]
    )
    U = {k: v[i] for k, v in U.items()}
    z = {y: process(U, W, y, GP[y], same) for y in GP}
    A = np.abs(np.column_stack(list(z.values())))
    gp = (np.log(4.0) - 2 * np.log1p(A**2 / 3) + 2 * np.log1p((A / 4) ** 2 / 3)).sum(1)
    q = dict(
        all=fl + np.where(o, -6.0, 0.0) + np.where(k < 0, -6.0, 0.0) + gp * 0.5,
        fl=fl,
        **{'f' + y: v for y, v in ev.items()},
        **f,
        o=o,
        k=k,
        n5=fD['m17'] * 1.0 + fD['m20'],
        gp=gp,
        **{'z' + y: v for y, v in z.items()},
        za=np.minimum(A, 8).mean(1),
        zn=(A > 3).sum(1),
        zl=np.log(A + 0.05).mean(1)
    )
    return pd.DataFrame({'a15_' + c: np.asarray(v, float) for c, v in q.items()}).astype(np.float32)
