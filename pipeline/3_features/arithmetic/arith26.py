"""T26 (same kind of table as T21, library in arith21.py, arith31.py): the number columns are summaries of n hidden items, n itself is NOT listed but follows from any two of the links below.
  f01 = c0 + c1*n + c2*j with whole j >= 0;  f04 = mean of whole numbers x (S = sum);  f07 = their sample standard deviation (n*sum(x^2) - S^2 = n(n-1) sd^2);  f12 = their kurtosis (adjusted excess, 4 decimals)
  f08 = entropy (nats, 4 decimals) of the frequencies of the types among the n items
  a second list, the n-1 gaps: f10 = sum, f11 = mean (one decimal more: 10*(f10+3) = (n-1)*(f11+6)), f09 = largest gap, f03 = sample sd (one decimal more), checked by the limits of the sd for a given sum and maximum
All released real rows pass every check with one common n.  feats(R, D): every n from 4 to 600 is tried, the one with the most evidence is taken; constants from the released real rows; no labels, no row order.   evidence: + log(1/chance) passed, - 6 failed, 0 cannot be made"""

import numpy as np, pandas as pd
from numba import njit
from arith21 import entropy, code, FV, FP, cand_lin, cand_frac, donors

C0, C1, C2 = -0.2769803536168341, -0.037937000019700545, 0.22154568401733404
ZM, CM, CS = 417517.803, 501021.262, 50102.13461


@njit(cache=True)
def kurQ(n, S, Q, G2, e4):
    """kurtosis when the sum of squares is known: is there a whole sum of cubes and fourth powers?  -> hit, expected number of chance solutions among those at least as simple"""
    mu = S / n
    V = float(n) * Q - float(S) * S
    m2 = V / n / n
    g = ((G2 * (n - 2.0) * (n - 3.0) / (n - 1.0)) - 6) / (n + 1.0) + 3
    w = e4 * n * m2 * m2 * (n - 2.0) * (n - 3.0) / ((n - 1.0) * (n + 1.0)) + 1e-7
    A = n * g * m2 * m2 - 6 * mu * mu * Q + 3 * n * mu**4 + 4 * mu * S
    pr = min(1.0, 2 * w / 12)
    ex = 0.0
    for z in range(0, 3000):
        live = False
        for sg in (1, -1):
            if z == 0 and sg == -1:
                continue
            P4 = A + 24 * mu * sg * z
            P3 = S + 6.0 * sg * z
            if P4 + w < Q + 12 * z or P4 - w > float(Q) * Q or P3 * P3 > Q * (P4 + w) + 1e-6:
                continue
            live = True
            ex += pr
            t = np.rint((P4 - Q) / 12)
            if abs(P4 - Q - 12 * t) <= w and t >= z:
                return True, ex
        if not live and z > 3 + abs(A) / 6:
            break
        if ex > 12:
            return True, ex
    return False, ex


@njit(cache=True)
def scan(v, m4, s7, k12, T, M, tl):
    """per row: best n, evidence of the checks j (f01), mean (f04), gap mean (f10, f11), sd (f07), kurtosis (f12); best evidence over all n of the pairs (f01,f04), (f04,f07), (f10,f11); S, Q, j"""
    N = len(v)
    O = np.zeros((N, 13))
    for i in range(N):
        bt = -1e9
        O[i, 8] = O[i, 9] = O[i, 10] = -6
        for n in range(4, 601):
            j = np.rint((v[i] - C0 - C1 * n) / C2)
            e1 = 8.0 if (abs(v[i] - C0 - C1 * n - C2 * j) <= tl and j >= 0) else -6.0
            S = np.rint((m4[i] - ZM) * n / CM)
            e2 = -np.log(min(1.0, 2.6 * n / CM)) if abs(m4[i] - ZM - CM * S / n) <= 1.3 else -6.0
            m = n - 1.0
            tol = 5.05 / m + 0.52
            c = min(1.0, 2 * tol * m * m / (10 * max(T[i], 0.5))) if T[i] > 0 else 1.0
            e3 = -6.0
            if abs(10 * T[i] / m - M[i]) <= tol:
                e3 = min(8.0, -np.log(c))
            e4 = 0.0
            e5 = 0.0
            Q = -1.0
            if e2 > 0:
                s = s7[i] / CS
                V = n * m * s * s
                w = n * m * 2 * s * (0.6 / CS) + 1e-6
                q = (V + S * S) / n
                z = S + 2 * np.rint((q - S) / 2)
                e4 = -6.0
                if abs(n * z - S * S - V) <= w and z >= abs(S):
                    e4 = min(8.0, -np.log(max(min(1.0, w / n), 1e-4)))
                    Q = z
                    if z * n - S * S <= 0.0:
                        e5 = 4.0 if k12[i] == 33333.0 else -6.0
                    else:
                        h, ex = kurQ(n, S, z, (k12[i] - 33333.0) / 1e4, 0.6e-4)
                        e5 = min(8.0, -np.log(max(1 - np.exp(-ex), 1e-4))) if h else -6.0
            t = e1 + e2 + e3 + e4 + e5
            if e1 > 0 and e2 > 0:
                O[i, 8] = max(O[i, 8], e1 + e2 - 3)
            if e2 > 0 and e4 > 0:
                O[i, 9] = max(O[i, 9], e2 + e4 - 3)
            if e3 > 0:
                O[i, 10] = max(O[i, 10], e3 - 2)
            if t > bt:
                bt = t
                O[i, 0] = n
                O[i, 1] = e1
                O[i, 2] = e2
                O[i, 3] = e3
                O[i, 4] = e4
                O[i, 5] = e5
                O[i, 6] = S
                O[i, 7] = Q
                O[i, 11] = j
                O[i, 12] = t
    return O


def gaps(n, T, X, s):
    """sd (x10) of n-1 numbers >= 0 with sum T and maximum X: inside the possible limits?  chance = width of the limits against the usual spread"""
    m = np.maximum(n - 1.0, 2)
    d = 0.5
    xl, xh = np.maximum(X - d, 0), np.minimum(X + d, T + d)
    lo = xl**2 + np.maximum(T - d - xl, 0) ** 2 / (m - 1)
    k = np.minimum(np.floor((T + d) / np.maximum(xh, 0.01)), m)
    hi = k * xh**2 + np.where(k < m, (T + d - k * xh) ** 2, 0)
    a = 10 * np.sqrt(np.maximum(lo - (T + d) ** 2 / m, 0) / (m - 1))
    b = 10 * np.sqrt(np.maximum(hi - (T - d) ** 2 / m, 0) / (m - 1))
    ok = (s >= a - 0.7) & (s <= b + 0.7) & (X <= T + 1) & (X >= T / m - 1)
    return np.where(ok, np.minimum(7, -np.log(np.clip((b - a + 1.4) / (s + 5), 1e-3, 1))), -6.0), np.clip(
        np.where(s < a, (s - a) / (a + 1), np.where(s > b, (s - b) / (b + 1), 0)), -1, 3
    )


C = dict(
    f03=(-1.035371985, 1.3986333761e-05),
    f04=(-0.833180607, 2.7170037547e-06),
    f07=(-0.505966577, 1.8061375816e-05),
    f08=(-4.301165507, 0.00018803879915),
    f09=(-1.117841802, 3.5501104692e-05),
    f10=(-1.185734189, 2.385953436e-05),
    f11=(-0.894571684, 3.788624377e-05),
    f12=(-1.027107074, 2.2394418502e-05),
)


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    T = K['f10'] + 3
    f = {}
    O = scan(D['f01'].values.astype(float), K['f04'], K['f07'], K['f12'], T, K['f11'] + 6, 9e-6)
    n = O[:, 0].astype(np.int64)
    eh = entropy(FV, FP, n, np.zeros(len(n), np.int64), K['f08'] / 1e4, 4)
    eg, rg = gaps(n, T, K['f09'] + 1, K['f03'] + 5)
    A = [O[:, 1], O[:, 2], O[:, 3], O[:, 4], O[:, 5], eh, eg]
    f['a_all'] = sum(np.clip(x, -6, 6) for x in A)
    f['a_bad'] = sum((x < -1) * 1.0 for x in A)
    for k, c in enumerate(('j', 'mean', 'gapmean', 'sd', 'ku')):
        f['a_' + c] = O[:, 1 + k]
    f['a_ent'], f['a_gap'], f['a_gapr'] = eh, eg, rg
    f['p_j_mean'], f['p_mean_sd'], f['p_gap'] = O[:, 8], O[:, 9], O[:, 10]
    m2 = 10 * T / np.maximum(K['f11'] + 6, 1)
    f['a_ngap'] = np.clip(np.log((m2 + 1) / n), -3, 3)
    f['a_logn'] = np.log(n)
    f['a_jn'] = np.clip(O[:, 11] / n, -1, 5)
    N = np.arange(4, 401.0)
    W = N * (N - 1)
    sd = (K['f07'] / CS)[:, None]
    w = W * 2 * sd * (0.6 / CS) + 1e-6
    y = W * sd * sd
    ok7 = (w > 0.25) | ((np.abs(y - np.rint(y)) <= w) & (y <= W * 40))
    ok = dict(f01=cand_lin(D['f01'].values, C0, C1, C2, 9e-6, N), f04=cand_frac(K['f04'], CM, N, 1.3, ZM))
    ok47 = ok['f04'] & ok7
    ok['f07'] = ok47
    f.update(donors(ok, n, N))
    f['s_f01_f07'] = (ok['f01'] & ok47 & (np.abs(N - n[:, None]) > 0.5)).any(1) * 1.0
    r = np.log((m2 + 1) / (np.maximum(n, 1) + 1.0))
    f['d_gap'] = np.clip(np.abs(r), 0, 4)
    f['g_gap'] = np.clip(
        np.abs(
            np.log(
                (m2 + 1)
                / (N[np.where(ok['f01'], np.abs(np.log((N + 1) / (m2[:, None] + 1))), 99.0).argmin(1)] + 1)
            )
        ),
        0,
        4,
    )
    return pd.DataFrame(f).astype(np.float32)
