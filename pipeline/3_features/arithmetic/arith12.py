"""T12: a row = n list entries (n = f28 + 4) with three hidden lists: quantity (whole numbers), price (whole cents), amount (whole cents).
  quantity: sum S = f26 - 16721, standard error f18, skewness f15 (adjusted, 4 decimals), kurtosis f19 (adjusted excess, 3), range f22:  V = n^2 (n-1) se^2 = n*sum(x^2) - S^2, whole sums of cubes and fourth powers
  price: mean f27 (n * mean = whole cents), standard error f14, skewness f06, kurtosis f21, range f10;   amount: mean f01 (n * mean = whole cents), standard error f05, skewness f03, kurtosis f07
  f04, f11, f25 = a/n (5 decimals);  f17, f20, f29 (numbers of different entries) <= n - 1;  one price only (f10 = 0): quantity and amount have the same skewness and kurtosis
All released real rows pass.  feats(R, D): constants from the released real rows, nothing fitted per call; no labels, no row order.   evidence: + log(1/chance) passed, - 6 failed, 0 cannot be made"""

import numpy as np, pandas as pd
from numba import njit
from arith20 import vcand, third, fourth
from arith21 import frac, code, ev, cand_frac, donors


@njit(cache=True)
def chainq(n, S, lo, hi, sk, ku, wk):
    """standard error -> skewness -> kurtosis of n whole numbers with sum S: evidence of the three checks, V"""
    m = len(n)
    E = np.zeros((m, 3))
    W = np.zeros(m)
    for i in range(m):
        if n[i] < 4:
            E[i, 0] = -6
            continue
        V, k, c = vcand(lo[i], hi[i], S[i], n[i])
        W[i] = V
        if k == 0:
            E[i, 0] = -6
            continue
        E[i, 0] = min(8.0, -np.log(max(c, 1e-4)))
        best = 0
        c1 = c2 = 1.0
        z0 = False
        for j in range(min(k, 12)):
            U = V + 2.0 * n[i] * j
            if U <= 0:
                if sk[i] == 0.0 and ku[i] == 0.0:
                    z0 = True
                continue
            p, w = third(n[i], S[i], U, sk[i] / 1e4)
            z = np.rint((p - S[i]) / 6)
            c1 = min(1.0, 2 * w / 6 * k)
            if abs(p - S[i] - 6 * z) > w:
                continue
            best = max(best, 1)
            P = S[i] + 6 * z
            Q = (U + float(S[i]) * S[i]) / n[i]
            q, w = fourth(n[i], S[i], U, P, ku[i] / 1e3)
            w *= 8.6
            z = np.rint((q - Q) / 12)
            c2 = min(1.0, 2 * w / 12)
            if abs(q - Q - 12 * z) <= w:
                best = 2
                W[i] = U
                break
        if z0:
            E[i, 1] = E[i, 2] = 3
            continue
        E[i, 1] = min(8.0, -np.log(max(c1, 1e-4))) if best > 0 else -6.0
        if best > 0:
            E[i, 2] = min(8.0, -np.log(max(c2, 1e-4))) if best > 1 else -6.0
    return E, W


def limits(V, t, r, n):
    """V = n * sum((x-mean)^2) of n numbers with range r lies between n r^2/2 and r^2 floor(n/2) ceil(n/2)"""
    lo = n * r * r / 2
    hi = r * r * np.floor(n / 2) * np.ceil(n / 2)
    ok = (V >= lo - t - 1) & (V <= hi + t + 1)
    return np.where(ok, 1.2, -6.0), np.clip(np.log((V + 1) / (lo + 1)), -4, 12)


def shape(a, b, n):
    """excess of the 4th over the squared 3rd standardised moment (>= 0 for real lists)"""
    g1 = a * (n - 2) / np.sqrt(n * (n - 1))
    b2 = (b * (n - 2) * (n - 3) / (n - 1) - 6) / (n + 1) + 3
    return b2 - g1 * g1 - 1, b2


def whole_sum(x, n, tol):
    y = x * n
    return ev(np.abs(y - np.rint(y)) <= tol * n + 1e-6, np.minimum(1, 2 * tol * n))


C = dict(
    f01=(-64.259080312, 2.6109239847e-06),
    f03=(-6.370712023, 2.7842921427e-05),
    f04=(-1.580055548, 0.00012562139833),
    f05=(-0.046659085, 2.2802192514e-06),
    f06=(-17.444420654, 4.3110425088e-05),
    f07=(-0.644210751, 1.5432550087e-05),
    f10=(-0.034990963, 8.2406891446e-06),
    f11=(-1.110194342, 4.2653641093e-05),
    f15=(-7.575972233, 2.1473958741e-05),
    f17=(-0.922024432, 0.0096610417772),
    f19=(-0.662586539, 1.3730252551e-05),
    f20=(-0.756231168, 0.039599072687),
    f21=(-0.391640609, 3.327335585e-06),
    f22=(-0.156643493, 0.00039538693394),
    f25=(-1.686737747, 4.1302874465e-05),
    f26=(-4.091572208, 0.00022077259775),
    f28=(-0.615729635, 0.003578902412),
    f29=(-1.309386091, 0.11247724855),
)
SE0, SEC, SET = -0.146185, 0.020203442, 1.7e-6
PZ, PC = -0.0015062, 2.55823e-5
QZ, QC = -0.018775, 6.52594e-5


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    ni = np.clip(K['f28'] + 4, 2, 20000).astype(np.int64)
    n = ni.astype(float)
    S = K['f26'] - 16721
    Si = np.clip(S, -4e6, 4e6).astype(np.int64)
    f = {}
    v18 = D['f18'].values.astype(float)
    se = (v18 - SE0) / SEC
    t = (SET + 1.2e-7 * np.abs(v18)) / SEC
    r = np.sqrt(n)
    sk, ku = K['f15'] - 322393, K['f19'] - 6000
    E, V = chainq(ni, Si, np.maximum(se - t, 0) * r, (se + t) * r, sk, ku, 1.0)
    V0 = n * n * (n - 1) * se * se
    tv = n * n * (n - 1) * 2 * np.abs(se) * t
    lq, rq = limits(V0, tv, K['f22'], n)
    sp = (D['f14'].values.astype(float) - QZ) / QC
    Vp = n * n * (n - 1) * sp * sp
    lp, rp = limits(Vp, n * n * (n - 1) * 2 * np.abs(sp) * (0.02 + 2e-4 * np.abs(sp)), K['f10'], n)
    lp = np.where((K['f10'] == 0) != (np.abs(sp) < 0.02), -6.0, lp)
    v27 = D['f27'].values.astype(float)
    am = (K['f01'] - 24602353) / 10
    pm = (v27 - PZ) / PC
    ea, ep = whole_sum(am, n, 0.0515 + 1.2e-8 * np.abs(K['f01'] - 24602353)), whole_sum(
        pm, n, 0.026 + 1.2e-7 * np.abs(v27) / PC
    )
    p4, p11, p25 = (frac(K[c], n, 1e5) for c in ('f04', 'f11', 'f25'))
    e1, _ = shape(sk / 1e4, ku / 1e3, n)
    e2, _ = shape((K['f03'] - 190250) / 1e4, (K['f07'] - 6000) / 1e3, n)
    e3, _ = shape((K['f06'] - 397240) / 1e4, (K['f21'] - 60000) / 1e4, n)
    sh = np.where((e1 < -0.02) | (e2 < -0.02) | (e3 < -0.02), -6.0, 0.5)
    cnt = np.where(np.maximum(np.maximum(K['f17'], K['f20']), K['f29']) <= n - 1, 0.5, -6.0)
    one = K['f10'] == 0
    eq1 = (np.abs((K['f03'] - 190250) - sk) <= 1) & (np.abs(K['f07'] - K['f19']) <= 1)
    eqp = (K['f06'] == 397240) & (K['f21'] == 60000)
    on = np.where(one, np.where(eq1 & eqp, 6.0, -6.0), np.where(eqp, -3.0, 0.0))
    A = [p4, p11, p25, E[:, 0], E[:, 1], E[:, 2], lq, lp, ea, ep, sh, cnt, on]
    f['a_all'] = sum(np.clip(x, -6, 6) for x in A)
    f['a_bad'] = sum((x < -1) * 1.0 for x in A)
    for nm, x in zip(
        ('p4', 'p11', 'p25', 'se', 'sk', 'ku', 'rq', 'rp', 'am', 'pm', 'shape', 'cnt', 'one'), A
    ):
        f['a_' + nm] = x
    f['r_q'], f['r_p'] = rq, rp
    for nm, x in (('q', e1), ('a', e2), ('p', e3)):
        f['b_' + nm] = np.sign(x) * np.log1p(np.minimum(np.abs(x), 1e4))
    N = np.arange(4, 801.0)
    out = ni > 800
    ok = {c: cand_frac(K[c], 1e5, N) for c in ('f04', 'f11', 'f25')}
    dn = donors(ok, np.minimum(n, 800), N)
    dn['s_f04_f25'] = (ok['f04'] & ok['f25'] & (np.abs(N - n[:, None]) > 0.5)).any(1) * 1.0
    for c, x in dn.items():
        f[c] = np.where(out, 0.0, x)
    return pd.DataFrame(f).astype(np.float32)
