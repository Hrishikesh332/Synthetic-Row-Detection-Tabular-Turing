"""Compiled version of dgp.py (own histogram trees in numba): explicit densities of every row under the donor chains and the forest density, on random parts of the reference, in random visiting orders
p1 = random forests, every number copied from one of the k real rows with the nearest predictions, categories drawn from the class probabilities (G1);  py = density of the real rows themselves by the same forests (rows of the leaf);  p4 = one tree per column with 20 rows per leaf, value of a random row of the leaf (G4);  p7 = adversarial random forest, leaves of 10, truncated normals (G7)
All densities are ratios to the column's marginal, numbers in windows on the rank scale (two widths).  For one visiting order the densities of a column are averaged over the random parts before the logarithm.
python dgf.py INDIR OUTDIR TABLES FITS       INDIR = cdeq folders (reference XR, rows XQ without any row of XR)   -> OUTDIR/{table}_{fit}.npz (scored rows only; dgf_in.py turns them into the feature group dgp)
env NO visiting orders, NBS random parts per order, NC trees of G4 per part, KN width of the neighbourhood of nearest predictions, TREES, N7 forests of G7, JB processes"""

import sys, os, time, json
import numpy as np, pandas as pd, numba as nb, math

E = lambda k, d: type(d)(os.environ.get(k, d))
HW = np.array([0.02, 0.07])
EPS = 0.04
NO, NB, NC, KN, TR, N7 = E('NO', 16), E('NBS', 6), E('NC', 3), E('KN', 24), E('TREES', 14), E('N7', 64)
MB = E('MB', 64)
LG = lambda v: np.log(np.maximum(v, 1e-9))
WK = 1 - np.abs(np.arange(KN) - (KN - 1) / 2) / (KN / 2 + 0.5)
WK = WK / WK.sum()


def ranks(s, v):
    return (np.searchsorted(s, v, 'left') + np.searchsorted(s, v, 'right')) / 2 / len(s)


@nb.njit(cache=True)
def tree(B, nbin, rows, w, y, K, feat, mtry, minleaf, NF, TH, LC, RC, VAL):
    """one tree on the rows (numbers of B, weights w). K = 1: y is a number (variance), K > 1: class numbers (Gini). fills NF feature, TH last bin of the left side, LC, RC children, VAL mean or class shares; returns the number of nodes"""
    n = len(rows)
    ix = np.arange(n)
    tmp = np.empty(n, np.int64)
    sa = np.empty(2 * n // minleaf + 8, np.int64)
    sb = np.empty_like(sa)
    sn = np.empty_like(sa)
    sp = 0
    sa[0] = 0
    sb[0] = n
    sn[0] = 0
    sp = 1
    nn = 1
    P = len(feat)
    fo = feat.copy()
    hw = np.zeros(256)
    hc = np.zeros(256)
    hy = np.zeros((256, K))
    tot = np.zeros(K)
    cl = np.zeros(K)
    while sp:
        sp -= 1
        a, b, v = sa[sp], sb[sp], sn[sp]
        W = 0.0
        tot[:] = 0
        q2 = 0.0
        for i in range(a, b):
            r = ix[i]
            W += w[r]
            if K == 1:
                tot[0] += w[r] * y[r]
                q2 += w[r] * y[r] * y[r]
            else:
                tot[int(y[r])] += w[r]
        for k in range(K):
            VAL[v, k] = tot[k] / W
        NF[v] = -1
        if b - a < 2 * minleaf:
            continue
        if K == 1:
            if q2 - tot[0] * tot[0] / W <= 1e-9 * W:
                continue
            base = tot[0] * tot[0] / W
        else:
            base = 0.0
            mx = 0.0
            for k in range(K):
                base += tot[k] * tot[k] / W
                mx = max(mx, tot[k])
            if mx >= W - 1e-9:
                continue
        best = base + 1e-9
        bf = -1
        bt = 0
        tried = 0
        for z in range(P):
            u = z + np.random.randint(0, P - z)
            fo[z], fo[u] = fo[u], fo[z]
            f = fo[z]
            m = nbin[f]
            for x in range(m):
                hw[x] = 0
                hc[x] = 0
                for k in range(K):
                    hy[x, k] = 0
            for i in range(a, b):
                r = ix[i]
                x = B[rows[r], f]
                hw[x] += w[r]
                hc[x] += 1
                if K == 1:
                    hy[x, 0] += w[r] * y[r]
                else:
                    hy[x, int(y[r])] += w[r]
            c = 0.0
            WL = 0.0
            cl[:] = 0
            const = True
            for x in range(m - 1):
                if hc[x] == 0:
                    continue
                c += hc[x]
                WL += hw[x]
                for k in range(K):
                    cl[k] += hy[x, k]
                if c == b - a:
                    break
                const = False
                if c < minleaf:
                    continue
                if b - a - c < minleaf:
                    break
                WR = W - WL
                g = 0.0
                for k in range(K):
                    g += cl[k] * cl[k] / WL + (tot[k] - cl[k]) ** 2 / WR
                if g > best:
                    best = g
                    bf = f
                    bt = x
            if not const:
                tried += 1
            if tried >= mtry:
                break
        if bf < 0:
            continue
        l = a
        h = 0
        for i in range(a, b):
            r = ix[i]
            if B[rows[r], bf] <= bt:
                ix[l] = r
                l += 1
            else:
                tmp[h] = r
                h += 1
        for i in range(h):
            ix[l + i] = tmp[i]
        NF[v] = bf
        TH[v] = bt
        LC[v] = nn
        RC[v] = nn + 1
        sa[sp], sb[sp], sn[sp] = a, l, nn
        sp += 1
        sa[sp], sb[sp], sn[sp] = l, b, nn + 1
        sp += 1
        nn += 2
    return nn


@nb.njit(cache=True)
def walk(B, i, NF, TH, LC, RC):
    v = 0
    while NF[v] >= 0:
        v = LC[v] if B[i, NF[v]] <= TH[v] else RC[v]
    return v


@nb.njit(cache=True)
def leafmean(la, u, lq, uq, h, o, f, n0):
    st = np.zeros(n0 + 2, np.int64)
    for x in la:
        st[x + 2] += 1
    for x in range(1, n0 + 2):
        st[x] += st[x - 1]
    us = np.empty(len(la))
    for i in range(len(la)):
        us[st[la[i] + 1]] = u[i]
        st[la[i] + 1] += 1
    for i in range(len(lq)):
        a, b = st[lq[i]], st[lq[i] + 1]
        x = y = 0
        for q in range(a, b):
            d = abs(uq[i] - us[q])
            y += d <= h[1]
            x += d <= h[0]
        if b > a:
            o[i, 0] += f * x / (b - a)
            o[i, 1] += f * y / (b - a)


@nb.njit(cache=True)
def column(seed, B, Q, nbin, feat, num, y, u, uq, yq, K, m, NB, NC, TR, leafs, l20, wk, h, R1, RY, R4):
    """densities of one column given the encoded earlier columns feat: adds the means over NB random parts (NB * NC for the single trees)"""
    np.random.seed(seed)
    m0 = len(B)
    n = len(Q)
    mx = m // 2 + 16
    NF = np.empty(mx, np.int64)
    TH = np.empty(mx, np.int64)
    LC = np.empty(mx, np.int64)
    RC = np.empty(mx, np.int64)
    VAL = np.empty((mx, 1 if num else K))
    P = len(feat)
    la = np.empty(m, np.int64)
    lq = np.empty(n, np.int64)
    one = np.ones(m)
    KN = len(wk)
    for p in range(NB):
        part = np.random.randint(0, m0, m)
        yp = y[part]
        ml = leafs[np.random.randint(0, len(leafs))]
        if num:
            mt = P if np.random.random() < 0.67 else max(int(0.7 * P), 1)
            pa = np.zeros(m)
            pq = np.zeros(n)
            up = u[part]
        else:
            mt = max(int(np.sqrt(P)), 1)
        for t in range(TR):
            cnt = np.zeros(m)
            for i in range(m):
                cnt[np.random.randint(0, m)] += 1
            ib = np.nonzero(cnt)[0]
            nn = tree(B, nbin, part[ib], cnt[ib], yp[ib], 1 if num else K, feat, mt, ml, NF, TH, LC, RC, VAL)
            for i in range(n):
                lq[i] = walk(Q, i, NF, TH, LC, RC)
            if num:
                for i in range(m):
                    la[i] = walk(B, part[i], NF, TH, LC, RC)
                    pa[i] += VAL[la[i], 0]
                for i in range(n):
                    pq[i] += VAL[lq[i], 0]
                leafmean(la, up, lq, uq, h, RY, 1.0 / (TR * NB), nn)
            else:
                for i in range(n):
                    v = VAL[lq[i], yq[i]] / (TR * NB)
                    R1[i, 0] += v
                    R1[i, 1] += v
                    RY[i, 0] += v
                    RY[i, 1] += v
        if num:
            s = np.argsort(pa + 1e-9 * np.random.random(m))
            sa = pa[s]
            us = up[s]
            for i in range(n):
                a = np.searchsorted(sa, pq[i]) - KN // 2
                a = max(0, min(a, m - KN))
                for q in range(KN):
                    d = abs(uq[i] - us[a + q])
                    if d <= h[1]:
                        R1[i, 1] += wk[q] / NB
                        if d <= h[0]:
                            R1[i, 0] += wk[q] / NB
        for c in range(NC):
            part = np.random.randint(0, m0, m)
            nn = tree(B, nbin, part, one, y[part], 1 if num else K, feat, P, l20, NF, TH, LC, RC, VAL)
            for i in range(n):
                lq[i] = walk(Q, i, NF, TH, LC, RC)
            if num:
                for i in range(m):
                    la[i] = walk(B, part[i], NF, TH, LC, RC)
                leafmean(la, u[part], lq, uq, h, R4, 1.0 / (NB * NC), nn)
            else:
                for i in range(n):
                    v = VAL[lq[i], yq[i]] / (NB * NC)
                    R4[i, 0] += v
                    R4[i, 1] += v


PG = np.linspace(-8, 8, 16001)
PT = np.array([0.5 * (1 + math.erf(x / math.sqrt(2))) for x in PG])


@nb.njit(cache=True)
def phi(x, PT):
    if x <= -8:
        return 0.0
    if x >= 8:
        return 1.0
    z = (x + 8) * 1000.0
    i = int(z)
    return PT[i] + (z - i) * (PT[i + 1] - PT[i])


@nb.njit(cache=True)
def forest7(seed, B, X, nbin, edge, isn, Q, XQ, LO, HI, MGI, pg, off, smin, m, trees, leaf, iters, PT, S, CW):
    """one adversarial random forest on m rows drawn from the reference; adds the density of the rows Q (two widths) to S and the density-weighted log terms of the columns to CW"""
    np.random.seed(seed)
    m0, d = B.shape
    n = len(Q)
    part = np.random.randint(0, m0, m)
    D = np.empty((2 * m, d), np.uint8)
    val = np.empty((2 * m, d), np.int64)
    for i in range(m):
        for j in range(d):
            val[i, j] = part[i]
            val[m + i, j] = part[np.random.randint(0, m)]
    mx = 2 * m // leaf * 2 + 16
    NF = np.empty((trees, mx), np.int64)
    TH = np.empty((trees, mx), np.int64)
    LC = np.empty((trees, mx), np.int64)
    RC = np.empty((trees, mx), np.int64)
    VAL = np.empty((mx, 1))
    NN = np.zeros(trees, np.int64)
    y = np.zeros(2 * m)
    y[:m] = 1
    feat = np.arange(d)
    mt = max(int(np.sqrt(d)), 1)
    lv = np.empty((trees, m), np.int64)
    for it in range(iters):
        for i in range(2 * m):
            for j in range(d):
                D[i, j] = B[val[i, j], j]
        op = np.zeros(2 * m)
        oc = np.zeros(2 * m)
        for t in range(trees):
            cnt = np.zeros(2 * m)
            for i in range(2 * m):
                cnt[np.random.randint(0, 2 * m)] += 1
            ib = np.nonzero(cnt)[0]
            NN[t] = tree(D, nbin, ib, cnt[ib], y[ib], 1, feat, mt, leaf, NF[t], TH[t], LC[t], RC[t], VAL)
            for i in range(2 * m):
                v = walk(D, i, NF[t], TH[t], LC[t], RC[t])
                if i < m:
                    lv[t, i] = v
                if cnt[i] == 0:
                    op[i] += VAL[v, 0]
                    oc[i] += 1
        ok = 0.0
        for i in range(2 * m):
            ok += (op[i] / max(oc[i], 1) > 0.5) == (i < m)
        if ok / (2 * m) <= 0.5 or it == iters - 1:
            break
        new = np.empty((m, d), np.int64)
        for i in range(m):
            t = np.random.randint(0, trees)
            l = lv[t, np.random.randint(0, m)]
            c = 0
            for x in range(m):
                c += lv[t, x] == l
            for j in range(d):
                r = np.random.randint(0, c)
                q = -1
                for x in range(m):
                    if lv[t, x] == l:
                        r -= 1
                        if r < 0:
                            q = x
                            break
                new[i, j] = part[q]
        for i in range(m):
            for j in range(d):
                val[m + i, j] = new[i, j]
    nv = off[d]
    lr = np.empty(d)
    SQ = 1.0
    for t in range(trees):
        n0 = NN[t]
        lo = np.full((n0, d), -np.inf)
        hi = np.full((n0, d), np.inf)
        cn = np.zeros(n0)
        mu = np.zeros((n0, d))
        sd = np.zeros((n0, d))
        ct = np.zeros((n0, nv + 1))
        for v in range(n0):
            f = NF[t, v]
            if f >= 0:
                l, r = LC[t, v], RC[t, v]
                for j in range(d):
                    lo[l, j] = lo[v, j]
                    hi[l, j] = hi[v, j]
                    lo[r, j] = lo[v, j]
                    hi[r, j] = hi[v, j]
                e = edge[f, TH[t, v]]
                hi[l, f] = min(hi[l, f], e)
                lo[r, f] = max(lo[r, f], e)
        for i in range(m):
            l = lv[t, i]
            cn[l] += 1
            for j in range(d):
                if isn[j]:
                    mu[l, j] += X[part[i], j]
                else:
                    ct[l, off[j] + int(X[part[i], j])] += 1
        for l in range(n0):
            if cn[l] > 0:
                for j in range(d):
                    mu[l, j] /= cn[l]
        for i in range(m):
            l = lv[t, i]
            for j in range(d):
                if isn[j]:
                    sd[l, j] += (X[part[i], j] - mu[l, j]) ** 2
        AA = np.zeros((n0, d))
        DD = np.ones((n0, d))
        for l in range(n0):
            if NF[t, l] >= 0:
                continue
            for j in range(d):
                if isn[j]:
                    s = max(math.sqrt(sd[l, j] / max(cn[l] - 1, 1)), smin[j])
                    sd[l, j] = s
                    AA[l, j] = phi((lo[l, j] - mu[l, j]) / s, PT) if lo[l, j] > -1e300 else 0.0
                    b = phi((hi[l, j] - mu[l, j]) / s, PT) if hi[l, j] < 1e300 else 1.0
                    DD[l, j] = max(b - AA[l, j], 1e-9)
        for i in range(n):
            l = walk(Q, i, NF[t], TH[t], LC[t], RC[t])
            c = cn[l]
            T0 = T1 = math.log(max(c, 0.05) / m)
            for j in range(d):
                if isn[j]:
                    if c < 1:
                        ra = rb = -3.9
                    else:
                        s = sd[l, j]
                        A = AA[l, j]
                        Z = DD[l, j]
                        Bb = A + Z
                        w = mu[l, j]
                        x = min(max(phi((LO[i, j, 0] - w) / s, PT), A), Bb)
                        z = min(max(phi((HI[i, j, 0] - w) / s, PT), A), Bb)
                        ra = math.log(0.98 * (z - x) / Z * MGI[i, j, 0] + 0.02)
                        x = min(max(phi((LO[i, j, 1] - w) / s, PT), A), Bb)
                        z = min(max(phi((HI[i, j, 1] - w) / s, PT), A), Bb)
                        rb = math.log(0.98 * (z - x) / Z * MGI[i, j, 1] + 0.02)
                else:
                    q = off[j] + int(XQ[i, j])
                    ra = rb = math.log(0.98 * (ct[l, q] + 0.5 * pg[q]) / (c + 0.5) / pg[q] + 0.02)
                T0 += ra
                T1 += rb
                lr[j] = rb
            S[i, 0] += math.exp(min(T0, 80.0))
            e = math.exp(min(T1, 80.0))
            S[i, 1] += e
            for j in range(d):
                CW[i, j] += e * lr[j]


H0 = json.load(
    open(
        next(
            p
            for p in (
                os.environ.get('H0F', '-'),
                'dgf_sizes.json',
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dgf_sizes.json'),
            )
            if os.path.exists(p)
        )
    )
)


def scored(z, src, full, NN=500, NA=1200):
    """rows that get densities: the same ones as in k_cdr.py, and the labelled rows"""
    r = np.random.RandomState(1000 + int(z['k']))
    sc = np.isin(src, ['test', 'L']) if full else src == 'L'
    if not full:
        for a in np.unique(src):
            if a in ('test', 'L', 'R', 'H'):
                continue
            w = np.where(src == a)[0]
            sc[r.permutation(w)[:NA] if a == 'A' else w[:NN]] = True
        if 'held' in z.files:
            h = z['held']
            sc[: len(h)] |= h
    return sc


def one(fi, fo, seed):
    t0 = time.time()
    z = np.load(fi)
    cols = [str(c) for c in z['cols']]
    isn = z['isnum'].astype(bool)
    src = z['src'].astype(str)
    XR, XQ = z['XR'].astype(float), z['XQ'].astype(float)
    m0 = len(XR)
    rs = np.random.RandomState(seed % 2**31)
    t = os.path.basename(fi)[:3]
    kf = int(os.path.basename(fi)[5:-4])
    sc = scored(z, src, 80 <= kf < 100)
    LV = [None if isn[j] else np.unique(np.r_[XR[:, j], XQ[:, j]]) for j in range(len(cols))]
    XQ = XQ[sc]
    n, d = XQ.shape
    hm = H0[t][0]
    mt = min(H0[t][1], m0)
    m = min(hm, mt)
    lf = lambda v: max(int(round(v * min(m / hm, 1.0))), 2)
    UR, UQ = np.zeros((m0, d)), np.zeros((n, d))
    MG = np.ones((n, d, 2))
    LO, HI = np.zeros((n, d, 2)), np.zeros((n, d, 2))
    smin = np.zeros(d)
    XC, QC = XR.copy(), XQ.copy()
    EB, EQ, NBN, FC = [], [], [], []
    YR, YQ, KL = [], [], []
    CB, CQ = np.zeros((m0, d), np.uint8), np.zeros((n, d), np.uint8)
    cb = np.zeros(d, np.int64)
    edge = np.zeros((d, 256))
    for j in range(d):
        if isn[j]:
            s = np.sort(XR[:, j])
            us = np.unique(s)
            UR[:, j], UQ[:, j] = ranks(s, XR[:, j]), ranks(s, XQ[:, j])
            g = np.diff(us)
            g = g.min() / 2 if len(g) else 1e-6
            smin[j] = max(g * 0.3, 1e-9)
            su = np.sort(UR[:, j])
            for w, h in enumerate(HW):
                LO[:, j, w] = np.minimum(np.quantile(s, np.clip(UQ[:, j] - h, 0, 1)), XQ[:, j] - g)
                HI[:, j, w] = np.maximum(np.quantile(s, np.clip(UQ[:, j] + h, 0, 1)), XQ[:, j] + g)
                MG[:, j, w] = (
                    np.searchsorted(su, UQ[:, j] + h + 1e-12, 'right')
                    - np.searchsorted(su, UQ[:, j] - h - 1e-12, 'left')
                ) / m0 + 1e-3
            if len(us) > MB:
                c = np.unique(np.quantile(s, np.linspace(0, 1, MB + 1)[1:-1], method='higher'))
                nx = np.searchsorted(us, c, 'right')
                c = (c + us[np.minimum(nx, len(us) - 1)]) / 2
                c = c[c < us[-1]]
            else:
                c = (us[1:] + us[:-1]) / 2
            a, b = np.searchsorted(c, XR[:, j], 'left'), np.searchsorted(c, XQ[:, j], 'left')
            EB.append(a[:, None])
            EQ.append(b[:, None])
            NBN += [len(c) + 1]
            FC += [j]
            CB[:, j], CQ[:, j] = a, b
            cb[j] = len(c) + 1
            edge[j, : len(c)] = c
            mu, sd = XR[:, j].mean(), XR[:, j].std() + 1e-9
            YR.append((XR[:, j] - mu) / sd)
            YQ.append(np.zeros(n, np.int64))
            KL.append(1)
        else:
            lv = LV[j]
            L = len(lv)
            a, b = np.searchsorted(lv, XR[:, j]), np.searchsorted(lv, XQ[:, j])
            EB.append(np.eye(L, dtype=np.uint8)[a])
            EQ.append(np.eye(L, dtype=np.uint8)[b])
            NBN += [2] * L
            FC += [j] * L
            MG[:, j] = ((np.bincount(a, minlength=L) + 0.5) / (m0 + 0.5 * L))[b][:, None]
            XC[:, j], QC[:, j] = a, b
            YR.append(a.astype(float))
            YQ.append(b.astype(np.int64))
            KL.append(L)
            CB[:, j], CQ[:, j] = np.minimum(a, 255), np.minimum(b, 255)
            cb[j] = min(L, 256)
            edge[j, : min(L, 256)] = np.arange(min(L, 256)) + 0.5
    EB, EQ = np.hstack(EB).astype(np.uint8), np.hstack(EQ).astype(np.uint8)
    NBN = np.array(NBN, np.int64)
    FC = np.array(FC)
    NM = ('1', 'y', '4')
    T = {k: np.zeros((NO, n, 2)) for k in NM}
    C = {k: np.zeros((n, d, 2)) for k in NM}
    cnt = np.zeros(d)
    lfs = np.array([lf(v) for v in (10, 12, 14)])
    for b in range(NO):
        o = rs.permutation(d)
        sb = np.arange(m0) if mt == m0 else rs.choice(m0, mt, replace=False)
        EBs = EB[sb]
        for q_ in range(1, d):
            j = o[q_]
            feat = np.where(np.isin(FC, o[:q_]))[0]
            R = {k: np.zeros((n, 2)) for k in NM}
            column(
                int(rs.randint(1 << 30)),
                EBs,
                EQ,
                NBN,
                feat,
                bool(isn[j]),
                YR[j][sb],
                UR[sb, j],
                UQ[:, j].copy(),
                YQ[j],
                KL[j],
                m,
                NB,
                NC,
                TR,
                lfs,
                lf(20),
                WK,
                HW,
                R['1'],
                R['y'],
                R['4'],
            )
            for k in NM:
                l = LG((1 - EPS) * R[k] / MG[:, j] + EPS)
                T[k][b] += l
                C[k][:, j] += l
            cnt[j] += 1
    lme = lambda A: (lambda M: M + np.log(np.exp(A - M).mean(0)))(A.max(0))
    O = {}
    cn = np.maximum(cnt, 1)[None, :, None]
    for k in NM:
        C[k] /= cn
    A_ = {k: lme(T[k]) for k in NM}
    t1 = time.time()
    if N7:
        off = np.zeros(d + 1, np.int64)
        pg = []
        for j in range(d):
            off[j + 1] = off[j] + (KL[j] if not isn[j] else 0)
            pg.append(
                (np.bincount(XC[:, j].astype(int), minlength=KL[j]) + 0.5) / (m0 + 0.5 * KL[j])
                if not isn[j]
                else np.zeros(0)
            )
        pg = np.r_[np.concatenate(pg), 1.0]
        S = np.zeros((n, 2))
        CW = np.zeros((n, d))
        MGI = 1 / MG
        for b in range(N7):
            sb = np.arange(m0) if mt == m0 else rs.choice(m0, mt, replace=False)
            forest7(
                int(rs.randint(1 << 30)),
                CB[sb],
                XC[sb],
                cb,
                edge,
                isn,
                CQ,
                QC,
                LO,
                HI,
                MGI,
                pg,
                off,
                smin,
                m,
                30,
                lf(10),
                5,
                PT,
                S,
                CW,
            )
        CW /= S[:, [1]] + 1e-300
        S = np.log(S / (N7 * 30) + 1e-300)
        for w, x in enumerate('ab'):
            O[f'dp_7{x}'] = S[:, w]
            O[f'dp_71{x}'] = S[:, w] - A_['1'][:, w]
            O[f'dp_74{x}'] = S[:, w] - A_['4'][:, w]
            O[f'dp_7y{x}'] = S[:, w] - A_['y'][:, w]
        O['d7_min'] = CW.min(1)
        for j, c in enumerate(cols):
            O[f'd7_{c}'] = CW[:, j]
    for w, x in enumerate('ab'):
        for k in NM:
            O[f'dp_{k}{x}'] = A_[k][:, w]
            O[f'dp_{k}m{x}'] = C[k][..., w].sum(1)
            O[f'dp_{k}l{x}'] = C[k][..., w].min(1)
        for k, l in (('1', '4'), ('1', 'y'), ('4', 'y')):
            G = T[k][..., w] - T[l][..., w]
            O[f'dp_{k}{l}{x}'] = A_[k][:, w] - A_[l][:, w]
            O[f'dp_{k}{l}g{x}'] = G.mean(0)
            O[f'dp_{k}{l}s{x}'] = G.std(0)
            O[f'dp_{k}{l}x{x}'] = lme(G)
            D = C[k][..., w] - C[l][..., w]
            O[f'dp_{k}{l}lo{x}'] = D.min(1)
            O[f'dp_{k}{l}hi{x}'] = D.max(1)
    D = C['1'][..., 1] - C['4'][..., 1]
    if isn.any():
        O['dp_num'], O['dp_numa'] = D[:, isn].sum(1), (C['1'][..., 0] - C['4'][..., 0])[:, isn].sum(1)
    if (~isn).any():
        O['dp_cat'] = D[:, ~isn].sum(1)
    for j, c in enumerate(cols):
        O[f'dp_{c}'] = D[:, j]
        O[f'dq_{c}'] = C['1'][:, j, 1]
        O[f'd4_{c}'] = C['4'][:, j, 1]
    F = pd.DataFrame(O).astype(np.float32).replace([np.inf, -np.inf], np.nan).fillna(-60.0)
    np.savez_compressed(
        fo + '.tmp.npz', F=F.values.astype(np.float16), sc=sc, src=src, names=np.array(list(F.columns))
    )
    os.replace(fo + '.tmp.npz', fo)
    W = np.full((len(sc), F.shape[1]), np.nan, np.float32)
    W[sc] = F.values
    F = pd.DataFrame(W, columns=F.columns)
    from sklearn.metrics import roc_auc_score as auc

    s_ = np.where(sc, src, '-')
    A = np.isin(s_, ['G1a', 'G1b'])
    B = s_ == 'G4'
    R = s_ == 'A'
    Q = s_ == 'G7'
    O9 = np.isin(s_, ['G9', 'G6a', 'G3'])
    f = lambda c, u, v: (
        auc(np.r_[np.ones(u.sum()), np.zeros(v.sum())], np.r_[F[c].values[u], F[c].values[v]])
        if u.any() and v.any()
        else np.nan
    )
    return (
        f'{os.path.basename(fo)} m {m} of {m0} (hidden {hm}) G1 against G4: '
        + ' '.join(f'{c} {f(c,A,B):.3f}' for c in ('dp_14a', 'dp_14b', 'dp_14gb'))
        + f' real: G1 {f("dp_1yb",A,R):.3f} {f("dp_1ygb",A,R):.3f} G4 {f("dp_4yb",B,R):.3f} {f("dp_4ygb",B,R):.3f}'
        + (
            f' G7 {f("dp_7yb",Q,R):.3f} G7 against G9, G6, G3 {f("dp_7b",Q,O9):.3f} {f("dp_7yb",Q,O9):.3f}'
            if N7
            else ''
        )
        + f' {t1-t0:.0f}s + {time.time()-t1:.0f}s'
    )


if __name__ == '__main__':
    from joblib import Parallel, delayed

    I, O, T, KS = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
    os.makedirs(O, exist_ok=True)
    J = [
        (f'{I}/{t}_{k}.npz', f'{O}/{t}_{k}.npz', int(t[1:]) * 100000 + int(k[1:]))
        for t in T
        for k in KS
        if os.path.exists(f'{I}/{t}_{k}.npz') and not os.path.exists(f'{O}/{t}_{k}.npz')
    ]
    for x in Parallel(int(os.environ.get('JB', 3)), return_as='generator')(delayed(one)(*j) for j in J):
        print(x, flush=True)
