"""Fit-specific correction of a generator with a LEARNED prior.  Every generator was fitted once per table; its density is the average density of my copies times exp(beta*phi(x) - A(beta)), phi = bins of every column.  How such single fits differ from the average is known from my simulated fits: beta_f is estimated for every simulated fit f, mean and covariance of the beta_f are the prior.  The posterior mode of beta for the real fit comes from the unlabelled test rows (mixture likelihood, EM, pi_i = present posterior of the row for g); five folds over the rows: a row is never scored by a beta that has seen it.
python tiltp.py TABLES RUN COMPO GENS WORKERS OUT     -> out/tilt/{OUT}_{t}.pkl like tilt.py    env NB bins (12), NS copies (8000), AL shrinkage of the covariance (.3), KAP factor on the prior covariance (1), TSEED, NSPL number of fold splits (3), FITS most fits used (80)"""

import sys, os

a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from common_i import load
from joblib import Parallel, delayed

E = os.environ.get
NB, NS, AL, KAP, NSPL, FITS = (
    int(E('NB', '12')),
    int(E('NS', '8000')),
    float(E('AL', '.3')),
    [float(x) for x in E('KAP', '1').split(',')],
    int(E('NSPL', '3')),
    int(E('FITS', '80')),
)
D = 'big/rawnn'
MINN = float(E('MINN', '20'))
BAL = int(E('BAL', '0'))
os.makedirs('out/tilt', exist_ok=True)
RUN, CO = (a + ['', '', ''])[1:3]


def post(t):
    """posterior over real and nine generators with the final detection and attribution"""
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
    P = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
    ix, L = P[0], np.asarray(P[1], float)
    te = load(t)[1]
    n = np.r_[len(te) - float(K['S']), np.asarray(K['n'], float)]
    L = L[~ix.duplicated()]
    ix = ix[~ix.duplicated()]
    return ix, L, n


def bins(N0, C0, NT, CT):
    """one-hot basis of the copies and of the test/labelled rows"""
    A, B = [], []
    for j in range(N0.shape[1]):
        v, w = N0[:, j], NT[:, j]
        u = np.unique(v)
        e = (
            (u[1:] + u[:-1]) / 2
            if len(u) <= NB
            else np.unique(np.quantile(v, np.linspace(0, 1, NB + 1)[1:-1]))
        )
        k = len(e) + 1
        A.append(np.eye(k, dtype=np.float32)[np.searchsorted(e, v, 'right')])
        B.append(np.eye(k, dtype=np.float32)[np.searchsorted(e, w, 'right')])
    for j in range(C0.shape[1]):
        v, w = C0[:, j].astype(int), CT[:, j].astype(int)
        u, n = np.unique(v, return_counts=True)
        u = u[n >= max(0.008 * len(v), 5)][:25]
        m = {x: i for i, x in enumerate(u)}
        k = len(u) + 1
        A.append(np.eye(k, dtype=np.float32)[[m.get(x, k - 1) for x in v]])
        B.append(np.eye(k, dtype=np.float32)[[m.get(x, k - 1) for x in w]])
    return np.hstack(A), np.hstack(B)


def newton(X0, fb, n, P, mu, b, it=8, tol=1e-3):
    """max  n (fb.b - log mean exp(X0 b)) - (b-mu)'P(b-mu)/2"""
    for _ in range(it):
        s = X0 @ b
        q = np.exp(s - s.max())
        q /= q.sum()
        m = q @ X0
        g = n * (fb - m) - P @ (b - mu)
        H = n * ((X0 * q[:, None]).T @ X0 - np.outer(m, m)) + P
        d = np.linalg.solve(H.astype(np.float64) + 1e-6 * np.eye(len(b)), g.astype(np.float64))
        st = min(1.0, 3.0 / max(np.abs(d).max(), 1e-9))
        b = (b + st * d).astype(np.float32)
        if np.abs(d).max() < tol:
            break
    return b


def balance(L, n, it=60):
    """posterior with class offsets so that the weights of every class add up to its known count (env BAL=1)"""
    lp = np.log(np.maximum(n, 1e-3) / n.sum())
    o = np.zeros(len(n))
    k = n > 5
    for _ in range(it):
        q = L + lp + o
        q = np.exp(q - np.logaddexp.reduce(q, 1)[:, None])
        s = q.sum(0)
        d = np.where(k, np.log(np.maximum(n, 1e-9) / np.maximum(s, 1e-9)), 0.0).clip(-1, 1)
        o += d - d[0]
        if np.abs(d[k]).max() < 1e-3:
            break
    return q, o


def fixsum(w, e, S):
    """weights w*s*e/(1-w+w*s*e) with s so that they add up to S"""
    lo, hi = -6.0, 6.0
    for _ in range(40):
        m = (lo + hi) / 2
        G = w * e * np.exp(m) / (1 - w + w * e * np.exp(m))
        if G.sum() > S:
            hi = m
        else:
            lo = m
    return G


def norm(X0, b):
    s = X0 @ b
    return np.log(np.mean(np.exp((s - s.max()).astype(np.float64)))) + s.max()


def one(t):
    ix, L, n = post(t)
    z = np.load(f'{D}/{t}.npz', allow_pickle=True)
    y = z['y'].astype(int)
    F = z['F'].astype(int)
    nT = int(z['nT'])
    rid = z['rid']
    key = pd.MultiIndex.from_arrays([['test'] * nT + ['L'] * (len(rid) - nT), rid])
    q = ix.get_indexer(key)
    assert (q >= 0).all()
    L = L[q]
    Q = L + np.log(np.maximum(n, 1e-3) / n.sum())
    Q = np.exp(Q - np.logaddexp.reduce(Q, 1)[:, None])
    Q = np.vstack([balance(L[:nT], n)[0], Q[nT:]]) if BAL else Q
    N_, C_ = z['N'], z['C']
    o = {}
    info = {}
    for g in [int(x) for x in a[3].split(',')]:
        if n[g] < MINN:
            continue
        rs = np.random.RandomState(5 + int(E('TSEED', '0')))
        ok = (y == g) & ((F >= 1000) & (F < 1700) | (F >= 200) & (F < 500))
        fs, fn = np.unique(F[ok], return_counts=True)
        fs = fs[fn >= 150]
        if len(fs) < 8:
            continue
        fs = np.sort(rs.permutation(fs)[:FITS])
        c = np.where(ok & np.isin(F, fs))[0]
        c0 = np.sort(rs.permutation(c)[:NS])
        al = np.r_[c0, c]
        X_, XT = bins(N_[al], C_[al], z['TN'], z['TC'])
        X0 = X_[: len(c0)]
        Xc = X_[len(c0) :]
        Fc = F[c]
        p = X0.shape[1]
        mean0 = X0.mean(0)
        R = np.eye(p, dtype=np.float32) * 2.0
        B = np.array(
            [
                newton(
                    X0,
                    Xc[Fc == f].mean(0),
                    float((Fc == f).sum()),
                    R,
                    np.zeros(p, np.float32),
                    np.zeros(p, np.float32),
                    it=6,
                    tol=0.02,
                )
                for f in fs
            ]
        )
        mu = B.mean(0)
        S = np.cov(B.T)
        S = (1 - AL) * S + AL * np.diag(np.diag(S)) + 1e-3 * np.eye(p)
        P1 = np.linalg.inv(S).astype(np.float32)
        w0 = Q[:nT, g]
        u = np.where(w0 > 0.01)[0]
        for kap in KAP:
            P = P1 / kap
            r = np.zeros(len(XT))
            r0 = np.zeros(len(X0))
            for sp in range(NSPL):
                fT = np.random.RandomState(100 * sp + int(E('TSEED', '0'))).randint(0, 5, nT)
                for f in list(range(5)):
                    tr = u[fT[u] != f]
                    b = mu * 0
                    G = w0[tr].copy()
                    Xt = XT[tr]
                    for em in range(int(E('EMI', '4'))):
                        b = newton(X0, (G @ Xt) / G.sum(), G.sum(), P, mu, b, it=3 if em == 0 else 2)
                        e = np.exp((Xt @ b - norm(X0, b)).clip(-15, 15))
                        G = (
                            w0[tr] * e / (1 - w0[tr] + w0[tr] * e)
                            if not BAL
                            else fixsum(w0[tr], e, w0[tr].sum())
                        )
                    v = XT @ b - norm(X0, b)
                    h = np.where(fT == f)[0]
                    r[h] += v[h] / NSPL
                    r[nT:] += v[nT:] / 5 / NSPL
                    r0 += (X0 @ b - norm(X0, b)) / 5 / NSPL
            k = g if len(KAP) == 1 else (g, kap)
            o[k] = dict(r=r, r0=r0, auc=0.0)
            info[k] = (
                round(n[g]),
                len(fs),
                round(float(np.sqrt(np.diag(S).mean())), 2),
                round(np.log1p(w0 * (np.exp(r[:nT]) - 1)).sum(), 1),
            )
    pd.to_pickle(dict(key=key, nT=nT, o=o), f'out/tilt/{a[5]}_{t}.pkl')
    return t, info


if __name__ == '__main__':
    tot = {}
    for t, s in Parallel(int(a[4]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in a[0].split(',')
    ):
        print(
            t,
            ' | '.join(f'G{k} n {v[0]} fits {v[1]} sd {v[2]} ev {v[3]:+.1f}' for k, v in s.items()),
            flush=True,
        )
        for k, v in s.items():
            tot[k] = tot.get(k, 0) + v[3]
    print('sum', tot)
