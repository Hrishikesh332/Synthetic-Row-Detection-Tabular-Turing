"""Composition of the test rows of every table with three facts: (1) the number S of synthetic rows (train + test - 3N/4, N = exact table size read off the scaled grids, nexact.py), (2) a generator that is present has at least 30 rows, (3) others are absent.
Markov chain over the set of present generators and their counts; likelihood = the model's calibrated likelihoods, flattened with TEMPER.   python compo3.py RUN [TEMPER] [STEPS]  -> out/compo3_{RUN}.pkl {table: dict(S, pres, n, nsd)}"""

import sys
from nexact import *
from joblib import Parallel, delayed
from scipy.special import gammaln


def n_table(t):
    """candidates (hidden rows, N, log evidence) with the design ranges: test-real share .19-.36 of N, synthetic share .145-.305 of the test rows"""
    f = os.environ.get('NTAB', 'out/ntab.pkl')
    O = pd.read_pickle(f) if os.path.exists(f) else {}
    if t in O:
        return O[t]
    C = cands(t)
    nr = int((load(t)[0].label == 'real').sum())
    te = len(load(t)[1])
    N = np.arange(int(nr / 0.565), int(nr / 0.385))
    S = nr + te - 0.75 * N
    ok = (S / te > 0.145) & (S / te < 0.305) & ((te - S) / N > 0.19) & ((te - S) / N < 0.36)
    N, S = N[ok], S[ok]
    LL = np.zeros(len(N))
    for c, s, fr, err, es, rs, sh, miss in C:
        if miss > 0 or sh < 0.7:
            continue
        e = 1.15 * err + 1e-10
        d = np.abs(N * fr - np.round(N * fr)) / N
        LL += np.log(0.97 * np.exp(-0.5 * (d / e) ** 2) / (e * 2.507) / N + 0.03)
    w = np.exp(LL - LL.max())
    w /= w.sum()
    return N, S, w


def chain(f, S_, wS, n, lam, pi, steps, seed, floor=30.0):
    """state: total S, set of present generators, weights w (uniform on the simplex) of the rows above the minimum; counts = floor + (S - floor*k) * w"""
    rs = np.random.RandomState(seed)
    keep = f[:, 1:].max(1) > 1e-7
    g = f[keep]
    m = (~keep).sum()
    S = int(S_[rs.choice(len(S_), p=wS)])
    wmax = int((S_.max()) // floor)

    def cnt(w, on, S):
        c = np.zeros(9)
        r = S - floor * on.sum()
        return (
            None
            if r < -1.5
            else (c.__setitem__(on, floor * min(1, S / (floor * on.sum())) + max(r, 0) * w[on]), c)[1]
        )

    def ll(c, S):
        p = np.r_[n - S, c] / n
        return lam * (np.log(g @ p + 1e-300).sum() + m * np.log(p[0]))

    p = np.r_[1 - S / n, np.full(9, S / n / 9)]
    for _ in range(300):
        q = f * p
        q /= q.sum(1, keepdims=True)
        s = q[:, 1:].sum(0)
        p = np.r_[1 - S / n, s / s.sum() * S / n]
    e = p[1:] * n
    on = e > rs.uniform(10, 22)
    if not on.any():
        on[e.argmax()] = True
    while floor * on.sum() > S + 1.5:
        j = np.where(on)[0]
        on[j[e[j].argmin()]] = False
    w = np.where(on, np.maximum(e - floor, 0.5), 0)
    w /= w.sum()
    c = cnt(w, on, S)
    cur = ll(c, S)
    out = []
    lo = np.log(pi / (1 - pi))
    for it in range(steps):
        u = rs.rand()
        w2, o2, S2 = w.copy(), on.copy(), S
        lq = 0.0
        I, J = np.where(on)[0], np.where(~on)[0]
        k = len(I)
        ok = True
        if u < 0.4 and k > 1:
            a, b = rs.choice(I, 2, replace=False)
            d = abs(rs.standard_cauchy()) * 0.05
            w2[a] -= d
            w2[b] += d
            ok = w2[a] >= 0
        elif u < 0.5 and k > 1:
            a, b = rs.choice(I, 2, replace=False)
            z = w2[a] + w2[b]
            v = rs.rand()
            w2[a], w2[b] = z * v, z * (1 - v)
        elif u < 0.65 and len(J):
            a = rs.choice(J)
            v = rs.beta(1, k)
            w2 *= 1 - v
            w2[a] = v
            o2[a] = True
            lq = lo + np.log(len(J) / (k + 1))
        elif u < 0.8 and k > 1:
            a = rs.choice(I)
            v = w2[a]
            ok = v < 1 - 1e-9
            if ok:
                w2[a] = 0
                w2 /= 1 - v
                o2[a] = False
                lq = -lo + np.log(k / (len(J) + 1))
        elif u < 0.92 and len(J):
            a, b = rs.choice(I), rs.choice(J)
            w2[b], w2[a] = w2[a], 0
            o2[a], o2[b] = False, True
        elif len(S_) > 1:
            S2 = int(S_[rs.choice(len(S_), p=wS)])
        else:
            ok = False
        if ok:
            c2 = cnt(w2, o2, S2)
            if c2 is not None:
                new = ll(c2, S2)
                if np.log(rs.rand()) < new - cur + lq:
                    w, on, S, c, cur = w2, o2, S2, c2, new
        if it >= steps // 5 and it % 4 == 0:
            out.append(np.r_[S, c])
    return np.array(out)


def job(t, L, lam, pi, steps):
    N, S, w = n_table(t)
    n = len(L)
    f = np.exp(L - L.max(1, keepdims=True)).astype(np.float64)
    q = w > 1e-4
    S_, w_ = np.round(S[q]).astype(int), w[q] / w[q].sum()
    u = np.unique(S_)
    wu = np.array([w_[S_ == x].sum() for x in u])
    X = [chain(f, u, wu, n, lam, pi, steps, s) for s in range(3)]
    A = np.concatenate(X)
    pc = np.array([(x[:, 1:] > 0).mean(0) for x in X])
    return t, dict(
        S=A[:, 0].mean(),
        Ssd=A[:, 0].std(),
        pres=(A[:, 1:] > 0).mean(0),
        n=A[:, 1:].mean(0),
        nsd=A[:, 1:].std(0),
        mix=float(np.abs(pc - pc.mean(0)).max()),
        draws=A[:: max(len(A) // 400, 1)],
        Smode=int(u[wu.argmax()]),
        Pmode=float(wu.max()),
    )


if __name__ == '__main__':
    run = sys.argv[1]
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    W = int(os.environ.get('EW', 4))
    if not os.path.exists('out/ntab.pkl'):
        pd.to_pickle(dict(zip(TABLES, Parallel(W)(delayed(n_table)(t) for t in TABLES))), 'out/ntab.pkl')
    O = pd.read_pickle(f'out/build21_{run}.pkl')
    J = []
    for t in TABLES:
        ix, L, p, Q, *_ = O[t]
        q = ix.get_level_values(0) == 'test'
        J.append((t, L[q] if len(L) != len(Q) else L))
    R = dict(Parallel(W)(delayed(job)(t, L, lam, float(os.environ.get('PI', 0.65)), steps) for t, L in J))
    pd.to_pickle(R, f'out/compo3_{run}.pkl')
    tot = 0
    for t in TABLES:
        r = R[t]
        e = O[t][3][:, 1:].sum(0)
        tot += r['pres'].sum()
        print(
            t,
            f"S {r['S']:.0f}±{r['Ssd']:.0f} (model {e.sum():.0f})",
            '| P(present)',
            ' '.join(f'{x:.2f}' for x in r['pres']),
            '| rows',
            ' '.join(f'{x:.0f}' for x in r['n']),
            '| before',
            ' '.join(f'{x:.0f}' for x in e),
            f"| chains differ {r['mix']:.2f}",
        )
    print('expected number of present pairs %.1f' % tot)
