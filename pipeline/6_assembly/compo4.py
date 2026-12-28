"""Composition of the test rows of every table, as compo3.py, with the structure of the counts that the well separated tables show without any assumption (out/ksub.py):
 (1) at most 7 of the 9 generators are present, fewer only if S < 210 (then S // 30), one exception in 27 tables; (2) a generator has at least 30 rows, most of the small ones exactly 30; (3) the largest ones share the same size, CAP * S.
Prior of a count c given S: FL at the minimum, TOP at the common size (sd .012 S), the rest uniform between them, a small tail above; the counts are independent given their sum S (normaliser Z_k(S) by convolution).
 (4) the level of the likelihood of real rows is a nuisance: for every possible S the level delta(S) is used for which the free estimate of S equals S, with a prior on delta (sd DSD .12; .5 for T06 T23 T27 T36, .25 for T14 T17 T25 T30);
     the likelihood counts relative to its free maximum at this level.
python compo4.py RUN [TEMPER] [STEPS] -> out/compo3_w4{RUN without w3/w4}.pkl (OUTN), same content as compo3.py     env CAP .2285, FL .47, TOP .33, CH chains, TABS tables, PK8 prior of eight generators"""

import sys, os
from compo3 import *
from numba import njit
from math import comb

CAP, FL, TOP, PK8 = [
    float(os.environ.get(k, d)) for k, d in (('CAP', 0.2285), ('FL', 0.47), ('TOP', 0.33), ('PK8', 0.006))
]
PK = {
    9: PK8 / 6,
    8: PK8,
    7: 1 - PK8 * 7 / 6 - 0.062,
    6: 0.055,
    5: 0.005,
    4: 0.0015,
    3: 4e-4,
    2: 8e-5,
    1: 2e-5,
}


def lset(k, S):
    """log prior of ONE set of k generators"""
    m = min(7, int(S // 30))
    p = (
        PK.get(k, 1e-12)
        if m >= 7
        else 0.93 if k == m else 0.06 if k == m - 1 else 0.008 if k < m else 0.002 if k == m + 1 else 1e-9
    )
    return np.log(p / comb(9, k)) if 0 < k < 10 else -1e9


def pmf(S):
    """prior of one count, integer grid 0..S"""
    x = np.arange(S + 1.0)
    hi = CAP * S
    p = np.zeros(S + 1)
    if S < 31:
        p[:] = 1
        return p / p.sum()
    f = np.where(x == 30, 0.86, np.where((x > 30) & (x < 33), 0.07, 0))
    p += FL * f / f.sum()
    sd = max(0.012 * S, 1.5)
    g = np.exp(-0.5 * ((x - hi) / sd) ** 2) * (x >= 30)
    p += TOP * g / max(g.sum(), 1e-9) if hi > 30 else 0
    u = ((x >= 30) & (x <= max(hi, 36))) * 1.0
    p += (1 - FL - TOP - 0.02) * u / u.sum()
    v = ((x >= 30) & (x <= max(0.36 * S, 45))) * 1.0
    p += 0.02 * v / v.sum()
    z = (x >= 30) * 1.0
    p += 1e-4 * z / z.sum()
    return p / p.sum()


def tab(S):
    p = pmf(S)
    q = np.fft.rfft(p, 2 * (S + 1))
    Z = np.full(10, 1e-300)
    c = np.ones_like(q)
    for k in range(1, 10):
        c = c * q
        r = np.fft.irfft(c, 2 * (S + 1))[: S + 1]
        Z[k] = max(r[S], 1e-14)
        c = np.fft.rfft(r, 2 * (S + 1))
    return np.log(np.maximum(p, 1e-12)), np.log(Z)


@njit(cache=True)
def lik(g, c, r0, m):
    s = 0.0
    for i in range(g.shape[0]):
        z = g[i, 0] * r0
        for j in range(9):
            z += g[i, j + 1] * c[j]
        s += np.log(z + 1e-300)
    return s + m * np.log(r0)


@njit(cache=True)
def pick(p, u):
    s = 0.0
    for i in range(len(p)):
        s += p[i]
        if u < s:
            return i
    return len(p) - 1


@njit(cache=True)
def run(g, m, n, SS, LP, LZ, LS, wS, c, iS, lam, steps, seed, R0, OFF):
    """c counts (integer valued), iS index of S; LP[iS,c] log prior of one count, LZ[iS,k], LS[iS,k] log prior of a set of size k"""
    np.random.seed(seed)
    S = SS[iS]
    cur = lam * (lik(g, c, R0[iS], m) - OFF[iS])
    out = np.zeros((steps // 4 + 1, 10))
    no = 0
    acc = 0
    for it in range(steps):
        u = np.random.rand()
        I = np.where(c > 0)[0]
        J = np.where(c == 0)[0]
        k = len(I)
        c2 = c.copy()
        i2 = iS
        lq = 0.0
        ok = False
        if u < 0.45 and k > 1:
            a = I[np.random.randint(k)]
            b = I[np.random.randint(k)]
            if a != b:
                x = pick(np.exp(LP[iS]), np.random.rand())
                y = int(c[a] + c[b] - x)
                if y >= 30 and x >= 30:
                    c2[a] = x
                    c2[b] = y
                    lq = LP[iS][y] - LP[iS][int(c[b])]
                    ok = True
        elif u < 0.55 and k > 1:
            a = I[np.random.randint(k)]
            b = I[np.random.randint(k)]
            if a != b and c[a] != c[b]:
                c2[a] = c[b]
                c2[b] = c[a]
                ok = True
        elif u < 0.65 and len(J) > 0:
            a = J[np.random.randint(len(J))]
            b = I[np.random.randint(k)]
            x = pick(np.exp(LP[iS]), np.random.rand())
            y = int(c[b] - x)
            if y >= 30 and x >= 30:
                c2[a] = x
                c2[b] = y
                lq = (
                    LS[iS, k + 1]
                    - LS[iS, k]
                    + LP[iS][y]
                    - LP[iS][int(c[b])]
                    + LZ[iS, k]
                    - LZ[iS, k + 1]
                    + np.log(len(J) / (k + 1))
                )
                ok = True
        elif u < 0.75 and k > 1:
            a = I[np.random.randint(k)]
            b = I[np.random.randint(k)]
            if a != b:
                y = int(c[a] + c[b])
                c2[a] = 0
                c2[b] = y
                lq = (
                    LS[iS, k - 1]
                    - LS[iS, k]
                    + LP[iS][y]
                    - LP[iS][int(c[b])]
                    + LZ[iS, k]
                    - LZ[iS, k - 1]
                    + np.log(k / (len(J) + 1))
                )
                ok = True
        elif u < 0.88 and len(J) > 0:
            a = I[np.random.randint(k)]
            b = J[np.random.randint(len(J))]
            c2[b] = c[a]
            c2[a] = 0
            ok = True
        elif len(SS) > 1:
            i2 = pick(wS, np.random.rand()) if np.random.rand() < 0.5 else -1
            if i2 < 0:
                i2 = min(max(iS + np.random.randint(-4, 5), 0), len(SS) - 1)
                lq = np.log(wS[i2] / wS[iS])
            b = I[np.random.randint(k)]
            y = int(c[b] + SS[i2] - S)
            if i2 != iS and y >= 30:
                c2[b] = y
                lq += LS[i2, k] - LS[iS, k] + LZ[iS, k] - LZ[i2, k]
                for j in I:
                    lq += LP[i2][int(c2[j])] - LP[iS][int(c[j])]
                ok = True
        if ok:
            new = lam * (lik(g, c2, R0[i2], m) - OFF[i2])
            if np.log(np.random.rand()) < new - cur + lq:
                c = c2
                iS = i2
                S = SS[iS]
                cur = new
                acc += 1
        if it >= steps // 5 and it % 4 == 0:
            out[no, 0] = S
            out[no, 1:] = c
            no += 1
    return out[:no], acc / steps


def start(f, n, S, k, rs):
    p = np.r_[1 - S / n, np.full(9, S / n / 9)]
    for _ in range(200):
        q = f * p
        q /= q.sum(1, keepdims=True)
        s = q[:, 1:].sum(0)
        p = np.r_[1 - S / n, s / s.sum() * S / n]
    e = p[1:] * n * np.exp(rs.normal(0, 0.25, 9))
    on = np.argsort(-e)[:k]
    c = np.full(9, 0.0)
    c[on] = 30
    r = int(S - 30 * k)
    w = e[on] / e[on].sum()
    x = np.floor(w * r)
    x[np.argmax(w)] += r - x.sum()
    c[on] += x
    return c


DSD = {**{t: 0.5 for t in ('T06', 'T23', 'T27', 'T36')}, **{t: 0.25 for t in ('T14', 'T17', 'T25', 'T30')}}


def free(g, m, n, d, p=None, it=400):
    """free class weights when the real class is raised by d"""
    h = g.copy()
    h[:, 0] *= np.exp(d)
    p = np.r_[0.75, np.full(9, 0.25 / 9)] if p is None else p.copy()
    for _ in range(it):
        q = h * p
        q /= q.sum(1, keepdims=True)
        z = q.sum(0)
        z[0] += m
        z /= n
        if np.abs(z - p).max() < 2e-6:
            break
        p = z
    return p


def job4(t, L, lam, steps, CH=4):
    N, S, w = n_table(t)
    n = len(L)
    f = np.exp(L - L.max(1, keepdims=True)).astype(np.float64)
    q = w > 1e-4
    S_, w_ = np.round(S[q]).astype(int), w[q] / w[q].sum()
    u = np.unique(S_)
    wu = np.array([w_[S_ == x].sum() for x in u])
    q = (wu > 0.002 * wu.max()) & (u >= 0.147 * n) & (u <= 0.303 * n)
    u, wu = u[q], wu[q] / wu[q].sum()
    keep = f[:, 1:].max(1) > 1e-5
    g = np.ascontiguousarray(f[keep])
    m = int((~keep).sum())
    mx = u.max() + 1
    LP = np.full((len(u), mx + 1), -30.0)
    LZ = np.zeros((len(u), 10))
    LS = np.zeros((len(u), 11))
    R0 = np.zeros(len(u))
    OFF = np.zeros(len(u))
    gd = np.arange(-1.5, 2.51, 0.1)
    P = []
    p = None
    for d in gd:
        p = free(g, m, n, d, None if p is None else np.maximum(p, 1e-4))
        P.append(p)
    P = np.array(P)
    sf = (1 - P[:, 0]) * n
    o = np.argsort(sf + 1e-9 * np.arange(len(sf))[::-1])
    dS = np.interp(u, sf[o], gd[o])
    out_ = (u < sf.min()) | (u > sf.max())
    sd = float(os.environ.get('DSDALL', 0)) or DSD.get(t, 0.12)
    ld = -0.5 * (dS / sd) ** 2 - np.where(out_, 30, 0)
    wu = wu * np.exp(ld - ld.max())
    wu /= wu.sum()
    q = wu > 1e-5
    u, wu, dS = u[q], wu[q] / wu[q].sum(), dS[q]
    LP, LZ, LS, R0, OFF = LP[q], LZ[q], LS[q], R0[q], OFF[q]
    for i, s in enumerate(u):
        a, b = tab(int(s))
        LP[i, : len(a)] = a
        LZ[i] = b
        LS[i] = [lset(k, s) for k in range(11)]
        R0[i] = (n - s) * np.exp(dS[i])
        p = free(g, m, n, dS[i], P[np.abs(gd - dS[i]).argmin()], 1500)
        c = p[1:] / p[1:].sum() * s
        OFF[i] = lik(g, c, R0[i], m)
    X = []
    ac = []
    for s in range(CH):
        rs = np.random.RandomState(s)
        i = int(rs.choice(len(u), p=wu))
        k = max(1, min(7, int(u[i] // 30)) - (s % 2) * (u[i] // 30 > 7))
        h = f.copy()
        h[:, 0] *= np.exp(dS[i])
        c = start(h, n, int(u[i]), k, rs)
        o, a = run(g, m, n, u.astype(np.int64), LP, LZ, LS, wu, c, i, lam, steps, s, R0, OFF)
        X.append(o)
        ac.append(a)
    A = np.concatenate(X)
    pc = np.array([(x[:, 1:] > 0).mean(0) for x in X])
    d = dict(zip(u, dS))
    D = np.array([d[int(x)] for x in A[:, 0]])
    return t, dict(
        S=A[:, 0].mean(),
        Ssd=A[:, 0].std(),
        pres=(A[:, 1:] > 0).mean(0),
        n=A[:, 1:].mean(0),
        nsd=A[:, 1:].std(0),
        mix=float(np.abs(pc - pc.mean(0)).max()),
        draws=A[np.random.RandomState(0).permutation(len(A))[:600]],
        Smode=int(u[wu.argmax()]),
        Pmode=float(wu.max()),
        acc=float(np.mean(ac)),
        lev=float(D.mean()),
        levmap={int(k): float(v) for k, v in d.items()},
    )


if __name__ == '__main__':
    run_ = sys.argv[1]
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30000
    W = int(os.environ.get('EW', 4))
    O = pd.read_pickle(f'out/build21_{run_}.pkl')
    J = []
    TB = os.environ.get('TABS')
    T_ = TB.split(',') if TB else TABLES
    for t in T_:
        ix, L, p, Q, *_ = O[t]
        q = ix.get_level_values(0) == 'test'
        J.append((t, np.asarray(L, float)[q] if len(L) != len(Q) else np.asarray(L, float)))
    R = dict(Parallel(W)(delayed(job4)(t, L, lam, steps, int(os.environ.get('CH', 4))) for t, L in J))
    out = os.environ.get('OUTN') or 'w4' + run_[3:]
    pd.to_pickle(R, f'out/compo3_{out}.pkl')
    tot = 0
    old = pd.read_pickle(f"out/compo3_{os.environ['CMP']}.pkl") if os.environ.get('CMP') else None
    for t in T_:
        r = R[t]
        tot += r['pres'].sum()
        print(
            t,
            f"S {r['S']:.0f}±{r['Ssd']:.0f} level {r['lev']:.2f}",
            'k %.1f' % r['pres'].sum(),
            '| P(present)',
            ' '.join(f'{x:.2f}' for x in r['pres']),
            '| rows',
            ' '.join(f'{x:3.0f}' for x in r['n']),
            f"| chains differ {r['mix']:.2f} acc {r['acc']:.2f}",
            ('| before ' + ' '.join(f'{x:.2f}' for x in old[t]['pres'])) if old else '',
        )
    print('expected number of present pairs %.1f' % tot, '->', out)
