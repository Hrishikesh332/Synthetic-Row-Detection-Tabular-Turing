"""T32 breaks the count rule (generator 8 about 20 rows, generator 9 about 180; the rule wants 82 and 124).  EM for the one real fit of generator 8 (learned prior of tiltp.py) under several compositions: does one likely fit explain the test rows with the counts of the rule?
python out/t32em.py TABLE RUN COMPO G "n1,..,n9;n1,..,n9" [KAPS]"""

import sys, os

b_ = sys.argv[1:]
sys.argv = ['x', 'x', '', '']
sys.path.insert(0, '.')
import tiltp as TP
from tiltp import *

t, RUN_, CO_, g = b_[0], b_[1], b_[2], int(b_[3])
HY = [np.array([float(x) for x in h.split(',')]) for h in b_[4].split(';')]
KA = [float(x) for x in (b_[5] if len(b_) > 5 else '1').split(',')]
TP.RUN, TP.CO = RUN_, CO_
ix, L, n0 = TP.post(t)
z = np.load(f'{D}/{t}.npz', allow_pickle=True)
y = z['y'].astype(int)
F = z['F'].astype(int)
nT = int(z['nT'])
rid = z['rid']
key = pd.MultiIndex.from_arrays([['test'] * nT + ['L'] * (len(rid) - nT), rid])
L = L[ix.get_indexer(key)][:nT]
N_, C_ = z['N'], z['C']
rs = np.random.RandomState(5)
ok = (y == g) & ((F >= 1000) & (F < 1700) | (F >= 200) & (F < 500))
fs, fn = np.unique(F[ok], return_counts=True)
fs = fs[fn >= 150]
fs = np.sort(rs.permutation(fs)[:FITS])
c = np.where(ok & np.isin(F, fs))[0]
c0 = np.sort(rs.permutation(c)[:NS])
al = np.r_[c0, c]
X_, XT = bins(N_[al], C_[al], z['TN'][:nT], z['TC'][:nT])
X0 = X_[: len(c0)]
Xc = X_[len(c0) :]
Fc = F[c]
p = X0.shape[1]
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
print(t, 'fits', len(fs), 'basis', p)
L = L - np.logaddexp.reduce(L, 1)[:, None]
OUT = {}
for h in HY:
    n = np.r_[nT - h.sum(), h]
    lp = np.log(np.maximum(n, 1e-2) / n.sum())
    base = np.logaddexp.reduce(L + lp, 1).sum()
    print(
        'composition',
        h.astype(int).tolist(),
        'without correction: log likelihood',
        round(
            base
            - np.logaddexp.reduce(L + np.log(np.maximum(np.r_[nT - HY[0].sum(), HY[0]], 1e-2) / nT), 1).sum(),
            1,
        ),
    )
    for kap in KA:
        best = None
        for start in ('w', 'flat'):
            P = P1 / kap
            b = mu * 0
            M = L.copy()
            for em in range(40):
                q = M + lp
                w = np.exp(q[:, g] - np.logaddexp.reduce(q, 1))
                if start == 'flat' and em < 3:
                    w = np.exp(
                        np.logaddexp(L[:, 8], L[:, 9]) - np.logaddexp.reduce(L + lp, 1) + np.log(n[g] / nT)
                    )
                    w = np.minimum(w, 1)
                b2 = newton(X0, (w @ XT) / w.sum(), w.sum(), P, mu, b, it=2)
                d = np.abs(b2 - b).max()
                b = b2
                M = L.copy()
                M[:, g] += (XT @ b - norm(X0, b)).clip(-15, 15)
                if em > 5 and d < 0.01:
                    break
            q = M + lp
            ll = np.logaddexp.reduce(q, 1).sum()
            pen = 0.5 * (b - mu) @ P @ (b - mu)
            W = np.exp(q - np.logaddexp.reduce(q, 1)[:, None])
            r = (ll - pen, ll - base, pen, W.sum(0), b, em, start)
            if best is None or r[0] > best[0]:
                best = r
        a0 = np.logaddexp.reduce(L + np.log(np.maximum(np.r_[nT - HY[0].sum(), HY[0]], 1e-2) / nT), 1).sum()
        print(
            f'   kap {kap}: with the fit: log likelihood {best[0]+best[2]-a0:+.1f} penalty {best[2]:.1f} total {best[0]-a0:+.1f} (steps {best[5]}, start {best[6]})  sum of weights G1..G9 {best[3][1:].round(0).astype(int).tolist()}'
        )
        OUT[tuple(h), kap] = best
pf = [0.5 * (x - mu) @ P1 @ (x - mu) for x in B]
print('penalty of my own fits: median %.0f, 90 %% %.0f' % (np.median(pf), np.quantile(pf, 0.9)))
pd.to_pickle(dict(OUT=OUT, key=key[:nT], XT=XT, X0=X0, mu=mu), f'out/t32em_{t}.pkl')
