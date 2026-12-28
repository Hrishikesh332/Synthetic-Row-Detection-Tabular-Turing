"""T31 (same kind of table as T21, library in arith21.py): the number columns are summaries of n hidden items (n = f10 + 7).
  f01 = mean of whole numbers x (sum S);  f08 = their kurtosis (adjusted excess, 3 decimals): there must be a sum of squares Q with whole sums of cubes (= S mod 6) and fourth powers (= Q mod 12), the smallest such Q gives a p-value
  f06, f09 = c0 + c1*n + c2*j with whole j (observed minus expected number);  f03 = entropy (nats, 3 decimals) of the frequencies of K = f05 + 1 types among n items
All released real rows pass (kurtosis 99.9 %).  feats(R, D): zeros, steps and coefficients are constants of the released real rows; no labels, no row order.   evidence: + log(1/chance) passed, - 6 failed, 0 cannot be made"""

import numpy as np, pandas as pd
from numba import njit
from arith21 import mean, lin, entropy, code, FV, FP, cand_lin, cand_frac, donors


@njit(cache=True)
def kur1(n, S, G2, e4, qx):
    """adjusted excess kurtosis G2 of n whole numbers with sum S, nothing else known: smallest sum of squares Q for which whole sums of cubes and fourth powers exist (-1 none, -2 not decidable), expected number of chance solutions up to there"""
    ex = 0.0
    mu = S / n
    if n < 4:
        return -2, 9.0
    g = ((G2 * (n - 2.0) * (n - 3.0) / (n - 1.0)) - 6) / (n + 1.0) + 3
    if g < 1 - 1e-3:
        return -1, 0.0
    for Q in range(abs(S), abs(S) + qx, 2):
        V = float(n) * Q - float(S) * S
        if V <= 0:
            continue
        m2 = V / n / n
        w = e4 * n * m2 * m2 * (n - 2.0) * (n - 3.0) / ((n - 1.0) * (n + 1.0)) + 1e-7
        A = n * g * m2 * m2 - 6 * mu * mu * Q + 3 * n * mu**4 + 4 * mu * S
        pr = min(1.0, 2 * w / 12)
        hit = False
        for sg in (1, -1):
            z = 0 if sg == 1 else 1
            while z < 4000:
                P4 = A + 24 * mu * sg * z
                P3 = S + 6.0 * sg * z
                if (
                    P4 + w < Q + 12 * z
                    or P4 - w > float(Q) * Q
                    or P3 * P3 > Q * (P4 + w) + 1e-6
                    or float(Q) * Q > n * (P4 + w) + 1e-6
                ):
                    if z == 0 and sg * mu > 0:
                        z += 1
                        continue
                    if P4 + w < Q + 12 * z and mu * sg <= 0.5:
                        break
                    if P4 - w > float(Q) * Q and mu * sg >= 0:
                        break
                    if 6 * z > float(Q) ** 1.5 + abs(S):
                        break
                    z += 1
                    continue
                ex += pr
                t = np.rint((P4 - Q) / 12)
                if abs(P4 - Q - 12 * t) <= w and t >= z:
                    hit = True
                z += 1
        if hit:
            return Q, ex
        if ex > 12:
            return -2, ex
    return -1, ex


@njit(cache=True)
def kurt(n, S, k, z, s, e4):
    m = len(n)
    E = np.zeros(m)
    Qb = np.full(m, -1.0)
    for i in range(m):
        if S[i] == 0 and k[i] == z:
            E[i] = 3
            Qb[i] = 0
            continue
        a = abs(S[i])
        if a > 3 * n[i] + 30 and a > 60:
            E[i] = 0
            continue
        q, ex = kur1(n[i], S[i], (k[i] - z) / s, e4, int(max(3 * n[i] + 30, min(a * a + 20, 4000))))
        Qb[i] = q
        E[i] = -6.0 if q == -1 else (0.0 if q == -2 else min(7.0, -np.log(max(1 - np.exp(-ex), 1e-4)) - 0.7))
    return E, Qb


C = dict(
    f01=(-0.811631023, 3.0155210065e-05),
    f02=(-0.842991081, 0.00033637558843),
    f03=(-3.729407302, 0.0013384431855),
    f05=(-1.393652913, 0.057696373871),
    f08=(-0.715370206, 0.00016924524584),
    f10=(-1.030153493, 0.022264265247),
)
LIN = dict(
    f06=(-0.17672087, -0.019438260, 0.113517242, 2.5e-4), f09=(0.00244504, -0.006069476, 0.018097229, 5.6e-5)
)


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    n = np.maximum(K['f10'] + 7, 1).astype(np.int64)
    f = {}
    em, S = mean(K['f01'], n, 38968.3625, 50102.1163, 0.85)
    ek, Q = kurt(n, S.astype(np.int64), K['f08'], 2800.0, 1e3, 0.52e-3)
    ek = np.where(em > 0, ek, 0)
    L = {c: lin(D[c].values.astype(float), n, *v) for c, v in LIN.items()}
    k = np.maximum(K['f05'] + 1, 1).astype(np.int64)
    eh = entropy(FV, FP, n, k, K['f03'] / 1e3, 3)
    e0 = entropy(FV, FP, n, np.zeros(len(n), np.int64), K['f03'] / 1e3, 3)
    A = [em, ek, eh] + [L[c][0] for c in LIN]
    f['a_all'] = sum(np.clip(x, -6, 5) for x in A)
    f['a_bad'] = sum((x < -1) * 1.0 for x in A)
    f['a_mean'], f['a_ku'], f['a_ent'], f['a_ent0'] = em, ek, eh, e0
    for c in LIN:
        f['a_' + c] = L[c][0]
        f['j_' + c] = np.clip((L[c][1]) / n, -1, 8)
    f['a_rest'] = np.minimum(np.abs((K['f01'] - 38968.3625) * n / 50102.1163 - S) * 2, 1)
    f['a_e'] = np.clip(n - k, -5, 60)
    f['a_q'] = np.clip(Q / n, -1, 6)
    N = np.arange(7, 301.0)
    ok = dict(
        f01=cand_frac(K['f01'], 50102.1163, N, 0.85, 38968.3625),
        f06=cand_lin(D['f06'].values, *LIN['f06'], N),
        f09=cand_lin(D['f09'].values, *LIN['f09'], N, 12.0),
    )
    f.update(donors(ok, n, N))
    f['s_f01_f09'] = (ok['f01'] & ok['f09']).any(1) * 1.0
    return pd.DataFrame(f).astype(np.float32)
