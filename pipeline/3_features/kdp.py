"""Exact likelihood of the first generator (feature group kdp).  G1 = a real row, every number moved by normal noise in the ranks (sd .045-.05, reflected), every category redrawn with probability .2:
p(x) = mean over the real rows r of prod_j K_j(x_j | r_j), estimated with the reference rows (released real rows and likely-real test rows; a test row is never its own source). The same sum with a narrower and a wider kernel tells which structure finer than the noise a row has.
Per row: log likelihood ratio against independent columns (all, numbers, categories) for three widths, their differences, how many real rows carry the sum, and per column log p(x_j | other columns) / p(x_j) for two widths.
python kdp.py IN OUT TABLES FITS WORKERS [SOURCES]     IN = folder of the encoded rows (cde_x.py export); files OUT/{table}_{fit}_a.pkl (source -> frame, all rows in the order of the other groups)"""

import sys, os, time, glob
import numpy as np, pandas as pd, numba as nb

G = 1024
SC = ((0.012, 0.05), (0.045, 0.2), (0.12, 0.2))


def table(s):
    """prefix sums of the reflected normal kernel on a grid of ranks: C[a,b] = integral of k(u|v) over u<a/G, v<b/G"""
    c = (np.arange(G) + 0.5) / G
    f = lambda d: np.exp(-0.5 * (d / s) ** 2) / (s * np.sqrt(2 * np.pi))
    K = f(c[:, None] - c[None]) + f(c[:, None] + c[None]) + f(2 - c[:, None] - c[None])
    K /= K.mean(0, keepdims=True)
    C = np.zeros((G + 1, G + 1))
    C[1:, 1:] = K.cumsum(0).cumsum(1)
    return C


@nb.njit(fastmath=True, cache=True)
def dens(qa, qb, lev, la, lb, nl, isn, qc, rc, share, C, q, self_, S, num, cat, col, neff, mx):
    """qa,qb cells of the query blocks (n x d), la,lb cells of the reference levels per column, lev level of every reference row; categories: codes qc, rc and shares"""
    n, d = qa.shape
    m = lev.shape[0]
    LK = np.empty((d, m), np.float32)
    K = np.empty(la.shape[1], np.float32)
    s = np.empty(m, np.float32)
    sn = np.empty(m, np.float32)
    sc = np.empty(m, np.float32)
    for i in range(n):
        s[:] = 0
        sn[:] = 0
        sc[:] = 0
        for j in range(d):
            if isn[j]:
                a, b = qa[i, j], qb[i, j]
                w = float(b - a)
                for l in range(nl[j]):
                    u, v = la[j, l], lb[j, l]
                    K[l] = np.log(max((C[b, v] - C[a, v] - C[b, u] + C[a, u]) / (w * (v - u)), 1e-7))
                for r in range(m):
                    x = K[lev[r, j]]
                    LK[j, r] = x
                    sn[r] += x
            else:
                p = share[i, j]
                e1 = np.float32(np.log(((1 - q) + q * p) / p))
                e0 = np.float32(np.log(q))
                c = qc[i, j]
                for r in range(m):
                    x = e1 if rc[r, j] == c else e0
                    LK[j, r] = x
                    sc[r] += x
        k = self_[i]
        t = -1e30
        tn = -1e30
        tc = -1e30
        for r in range(m):
            if r == k:
                continue
            s[r] = sn[r] + sc[r]
            t = max(t, s[r])
            tn = max(tn, sn[r])
            tc = max(tc, sc[r])
        z = 0.0
        zn = 0.0
        zc = 0.0
        z2 = 0.0
        mm = m - (1 if k >= 0 else 0)
        for r in range(m):
            if r == k:
                s[r] = 0.0
                continue
            e = np.exp(s[r] - t)
            s[r] = e
            z += e
            z2 += e * e
            zn += np.exp(sn[r] - tn)
            zc += np.exp(sc[r] - tc)
        S[i] = np.log(z / mm) + t
        num[i] = np.log(zn / mm) + tn
        cat[i] = np.log(zc / mm) + tc
        neff[i] = np.log(z * z / z2)
        mx[i] = 1 / z
        for j in range(d):
            y = 0.0
            for r in range(m):
                y += s[r] * np.exp(-LK[j, r])
            col[i, j] = np.log(z / y) if y > 0 else 0.0


def feats(XR, XQ, isn, sem, cols):
    n, d = XQ.shape
    w = np.where(sem)[0]
    REF = np.vstack([XR, XQ[w]])
    m = len(REF)
    self_ = np.full(n, -1)
    self_[w] = len(XR) + np.arange(len(w))
    qa, qb = np.zeros((n, d), np.int64), np.ones((n, d), np.int64)
    lev = np.zeros((m, d), np.int64)
    la, lb, nl = [], [], np.zeros(d, np.int64)
    qc = np.zeros((n, d), np.int64)
    rc = np.zeros((m, d), np.int64)
    share = np.ones((n, d))
    for j in range(d):
        if isn[j]:
            v = np.sort(REF[:, j])
            cell = lambda x: (
                np.floor(np.searchsorted(v, x, 'left') / m * G).astype(int),
                np.ceil(np.searchsorted(v, x, 'right') / m * G).astype(int),
            )
            u, l = np.unique(REF[:, j], return_inverse=True)
            lev[:, j] = l

            def fix(a, b):
                a = np.minimum(a, G - 1)
                b = np.maximum(b, a + 1)
                return a, np.minimum(b, G)

            a, b = fix(*cell(u))
            la.append(a)
            lb.append(b)
            nl[j] = len(u)
            qa[:, j], qb[:, j] = fix(*cell(XQ[:, j]))
        else:
            u, l = np.unique(np.r_[REF[:, j], XQ[:, j]], return_inverse=True)
            rc[:, j] = l[:m]
            qc[:, j] = l[m:]
            share[:, j] = ((np.bincount(l[:m], minlength=len(u)) + 0.5) / (m + 0.5 * len(u)))[l[m:]]
            la.append(np.zeros(1, int))
            lb.append(np.ones(1, int))
    L = max(len(a) for a in la)
    LA, LB = np.zeros((d, L), np.int64), np.ones((d, L), np.int64)
    for j in range(d):
        LA[j, : len(la[j])] = la[j]
        LB[j, : len(lb[j])] = lb[j]
    O = {}
    T = []
    for s, q in SC:
        S, N, Z, E, M = [np.zeros(n) for _ in range(5)]
        V = np.zeros((n, d))
        dens(qa, qb, lev, LA, LB, nl, np.asarray(isn, bool), qc, rc, share, CT[s], q, self_, S, N, Z, V, E, M)
        h = f'{int(s*1000):03d}'
        O[f'kd_{h}'] = S
        O[f'kd_{h}n'] = N
        O[f'kd_{h}c'] = Z
        O[f'kd_{h}e'] = E
        O[f'kd_{h}m'] = M
        T.append((S, N, V))
    O['kd_d1'] = T[1][0] - T[0][0]
    O['kd_d2'] = T[2][0] - T[1][0]
    O['kd_d1n'] = T[1][1] - T[0][1]
    O['kd_d2n'] = T[2][1] - T[1][1]
    for j, c in enumerate(cols):
        O[f'kb_{c}'] = T[1][2][:, j]
        O[f'ka_{c}'] = T[0][2][:, j] - T[1][2][:, j]
    O['kd_mn'] = T[1][2].min(1)
    O['kd_amn'] = (T[0][2] - T[1][2]).min(1)
    O['kd_amx'] = (T[0][2] - T[1][2]).max(1)
    return pd.DataFrame({a: np.asarray(v, np.float32) for a, v in O.items()})


def smaller(i, t, k, XR, sem):
    """SUB = share of the reference that is kept (own random part per fit); REFLIKE = folder of the training fits: the scoring passes keep as many reference rows as these have"""
    if os.environ.get('SUB'):
        a = b = float(os.environ['SUB'])
    elif os.environ.get('REFLIKE'):
        g = sorted(glob.glob(f"{os.environ['REFLIKE']}/{t}_f10*.npz"))[:4]
        c = [np.load(x) for x in g]
        a = np.mean([len(x['XR']) for x in c]) / len(XR)
        b = np.mean([x['sem'].sum() for x in c]) / max(sem.sum(), 1)
    else:
        return sem, XR
    rs = np.random.RandomState(int(k[1:]) + 7919 * int(t[1:]) + int(os.environ.get('SEEDX', 0)))
    a, b = min(a, 1.0), min(b, 1.0)
    XR = XR[np.sort(rs.permutation(len(XR))[: int(round(a * len(XR)))])]
    w = np.where(sem)[0]
    w = w[np.sort(rs.permutation(len(w))[: int(round(b * len(w)))])]
    sem = np.zeros(len(sem), bool)
    sem[w] = True
    return sem, XR


def one(i, o, t, k, SO):
    f = f'{i}/{t}_{k}.npz'
    g = f'{o}/{t}_{k}_a.pkl'
    if os.path.exists(g) or not os.path.exists(f):
        return
    t0 = time.time()
    z = np.load(f)
    src = z['src'].astype(str)
    XQ = z['XQ'].astype(float)
    sem = np.zeros(len(src), bool)
    sem[: len(z['sem'])] = z['sem']
    XR = z['XR'].astype(float)
    sem, XR = smaller(i, t, k, XR, sem)
    q = np.ones(len(src), bool) if SO is None else np.isin(src, SO) | sem
    F = feats(XR, XQ[q], z['isnum'].astype(bool), sem[q], [str(c) for c in z['cols']])
    s = src[q]
    pd.to_pickle(
        {a: F[s == a].reset_index(drop=True) for a in dict.fromkeys(s) if SO is None or a in SO}, g + '.tmp'
    )
    os.replace(g + '.tmp', g)
    return t, k, f'{time.time()-t0:.1f}s', F.shape


CT = {s: table(s) for s, _ in SC}
if __name__ == '__main__':
    from joblib import Parallel, delayed

    i, o, T, K, W = sys.argv[1:6]
    SO = sys.argv[6].split(',') if len(sys.argv) > 6 else None
    os.makedirs(o, exist_ok=True)
    K = [
        f'f{k}'
        for x in K.replace('f', '').split(',')
        for k in (range(int(x.split('-')[0]), int(x.split('-')[1]) + 1) if '-' in x else [int(x)])
    ]
    n = 0
    for r in Parallel(int(W), return_as='generator_unordered', batch_size=1)(
        delayed(one)(i, o, t, k, SO) for t in T.split(',') for k in K
    ):
        if r:
            n += 1
            (n < 4 or n % 50 == 0) and print(*r, flush=True)
    print('files', n)
