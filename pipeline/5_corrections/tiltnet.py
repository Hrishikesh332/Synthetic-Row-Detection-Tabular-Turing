"""Fit-specific correction of the generators 3 and 8 with LEARNED features (fitnet.py): a network learns from the plain values which of my simulated fits made a copy; its narrow last layer spans the ways in which single fits differ; the coordinates of the one real fit come from the unlabelled test rows (EM, prior from fits the network has not seen, five folds over the rows: a row is never scored by coordinates that have seen it).
python tiltnet.py TABLES RUN COMPO OUT     -> out/tilt/{OUT}_{t}.pkl like tiltp.py       env GG (3,8), NSPL fold splits (4), EMI rounds (4), NSEED networks per table and generator (1), MINN (20), KN factors on the prior covariance (2,1: the first one goes to OUT, the second one to OUTk)"""

import sys, os, time

a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
import numpy as np, pandas as pd

os.environ.setdefault('KAP', '1')
import tiltp as TP

TP.RUN, TP.CO = a[1], a[2]
import fitnet as FN
from simnetB import prior, solve, norm

D = 'big/rawnn14'
E = os.environ.get
GG = [int(x) for x in E('GG', '3,8').split(',')]
KN = [float(x) for x in E('KN', '2,1').split(',')]
NSPL, EMI, NSEED, MINN = int(E('NSPL', '4')), int(E('EMI', '4')), int(E('NSEED', '1')), float(E('MINN', '20'))


def one(t):
    t0 = time.time()
    ix, L, n = TP.post(t)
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
    N, C = z['N'], z['C']
    TN, TC = z['TN'], z['TC']
    o = {}
    info = {}
    for g in GG:
        if n[g] < MINN:
            continue
        ok = (y == g) & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)) | ((F >= 30) & (F < 100)))
        fs, fn = np.unique(F[ok], return_counts=True)
        fs = fs[fn >= 150]
        if len(fs) < 12:
            continue
        w0 = Q[:nT, g]
        r = np.zeros((len(KN), len(TN)))
        R0 = np.zeros((len(KN), 8000))
        st = []
        for sd in range(NSEED):
            rs = np.random.RandomState(int(t[1:]) + g + 1000 * sd)
            q = np.where(ok & np.isin(F, fs))[0]
            q = np.concatenate(
                [
                    rs.permutation(v)[:1200]
                    for v in np.split(
                        q[np.argsort(F[q], kind='stable')],
                        np.cumsum(np.unique(F[q], return_counts=True)[1])[:-1],
                    )
                ]
            )
            net, u, fo = FN.train(N[q], C[q], F[q], seed=int(t[1:]) + 1000 * sd)
            c0 = np.sort(rs.permutation(q)[:8000])
            E0 = FN.embed(net, N[c0], C[c0])
            m0, s0 = E0.mean(1, keepdims=True), E0.std(1, keepdims=True) + 1e-6
            f_ = lambda A: ((A - m0) / s0).astype(np.float32)
            X0 = f_(E0)
            Xc = f_(FN.embed(net, N[q], C[q]))
            XT = f_(FN.embed(net, TN, TC))
            st.append(-net.info[0])
            for m in range(FN.M):
                k = np.isin(F[q], u[fo == m])
                mu, P1, _, tr_ = prior(X0[m], Xc[m][k], F[q][k])
                for sp in range(NSPL):
                    fT = np.random.RandomState(100 * sp + 7 * m + sd).randint(0, 5, nT)
                    for f in range(5):
                        tr = fT != f
                        h = np.where(fT == f)[0]
                        W = 1 / (FN.M * NSPL * NSEED)
                        for j, kn in enumerate(KN):
                            b = solve(X0[m], XT[m][:nT][tr], w0[tr], mu, P1 / kn, em=EMI)
                            nz = norm(X0[m], b)
                            v = XT[m] @ b - nz
                            r[j, h] += v[h] * W
                            r[j, nT:] += v[nT:] / 5 * W
                            R0[j] += (X0[m] @ b - nz) / 5 * W * (sd == 0)
        R0 = R0 * NSEED
        o[g] = (r, R0)
        info[g] = (
            round(n[g]),
            len(fs),
            round(float(np.mean(st)), 2),
            round(float(np.std(r[0, :nT][w0 > 0.5])), 2) if (w0 > 0.5).sum() > 3 else 0,
            *[round(float(np.log1p(w0 * (np.exp(r[j, :nT]) - 1)).sum()), 1) for j in range(len(KN))],
        )
    for j in range(len(KN)):
        pd.to_pickle(
            dict(key=key, nT=nT, o={g: dict(r=v[0][j], r0=v[1][j], auc=0.0) for g, v in o.items()}),
            f"out/tilt/{a[3]}{'k'*j}_{t}.pkl",
        )
    return info, time.time() - t0


if __name__ == '__main__':
    tot = {}
    for t in a[0].split(','):
        EMI = 30 if t in E('LONGT', 'T32').split(',') else int(E('EMI', '4'))
        s, dt = one(t)
        print(
            t,
            ' | '.join(
                f'G{k} n {v[0]} fits {v[1]} gain {v[2]} sd {v[3]} ev {v[4]:+.1f} {v[-1]:+.1f}'
                for k, v in s.items()
            ),
            f'{dt:.0f}s',
            flush=True,
        )
        for k, v in s.items():
            tot[k] = tot.get(k, 0) + v[4]
    print('sum', tot)
