"""second part of the simulation: corrections with learned features (fitnet.py) for the pseudo-real fits of simnetA.py, compared with the corrections in use (trees and prior, simt/v1_*.pkl, same rows)
env BASE (base) = files of simnetA.py, GG = generators (default 3 and 8)
python simnetB.py run TABLES OUT      -> simt/{OUT}_{t}.pkl           python simnetB.py show OUT [TABLES]      gain of the attribution AUC, 500 x sum over the generators of a table"""

import sys, os, time, glob, re

_a = sys.argv[1:]
import numpy as np, pandas as pd

OD = 'big/simt'
D = 'big/rawnn14'
nm = lambda B: B - np.logaddexp.reduce(B, 1)[:, None]


def newton(X0, fb, n, P, mu, b, it=8, tol=1e-3):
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


def norm(X0, b):
    s = X0 @ b
    return np.log(np.mean(np.exp((s - s.max()).astype(np.float64)))) + s.max()


def prior(X0, Xh, Fh, AL=0.3, R0=2.0):
    """mean and precision of z from fits the member has not seen; the noise of the single estimates is taken out of the covariance"""
    p = X0.shape[1]
    R = np.eye(p, dtype=np.float32) * R0
    u = np.unique(Fh)
    B = []
    V = []
    for f in u:
        x = Xh[Fh == f]
        b = newton(
            X0, x.mean(0), float(len(x)), R, np.zeros(p, np.float32), np.zeros(p, np.float32), it=8, tol=0.02
        )
        B.append(b)
        V.append(np.diag(np.linalg.inv(len(x) * np.cov(x.T) + R)))
    B = np.array(B)
    mu = B.mean(0)
    S = np.cov(B.T)
    d = np.diag(S)
    S = (1 - AL) * S + AL * np.diag(d)
    k = np.clip(1 - np.array(V).mean(0) / np.maximum(d, 1e-9), 0.15, 1) ** 0.5
    S = S * k[:, None] * k[None] + 1e-4 * np.eye(p)
    return (
        mu.astype(np.float32),
        np.linalg.inv(S).astype(np.float32),
        float(np.sqrt(np.diag(S).mean())),
        float(k.mean() ** 2),
    )


def solve(X0, Xt, w0, mu, P1, em=4):
    u = np.where(w0 > 0.01)[0]
    Xu = Xt[u]
    b = mu * 0
    W = w0[u].copy()
    for i in range(em):
        b = newton(X0, (W @ Xu) / W.sum(), W.sum(), P1, mu, b, it=3 if i == 0 else 2)
        e = np.exp((Xu @ b - norm(X0, b)).clip(-15, 15))
        W = w0[u] * e / (1 - w0[u] + w0[u] * e)
    return b


def mixfit(Qt, w0, Qe, Q0, rho, lr=0.01):
    """weights of the simulated fits from the test rows (likelihood of the rows with weight w0, tempered with rho), correction = log of the weighted mean ratio; lr = share of the plain mean of all fits"""
    ok = Qt[0] > -90
    q = Qt[:, ok].astype(float)
    l = np.log1p(w0[:, None] * (np.exp(q.clip(-20, 20)) - 1)).sum(0) * rho
    p = np.exp(l - l.max())
    p /= p.sum()
    f = lambda Z: np.log((1 - lr) * (np.exp(Z[:, ok].astype(float).clip(-30, 20)) @ p) + lr)
    r0 = f(Q0)
    nz = np.log(np.mean(np.exp(r0)))
    return f(Qe) - nz, r0 - nz


RHO = (0.03, 0.1, 0.3, 1.0)


def run(tables, out):
    import fitnet as FN

    for t in tables:
        fb = f"{OD}/{os.environ.get('BASE','base')}_{t}.pkl"
        if not os.path.exists(fb):
            print(t, 'no base')
            continue
        S = pd.read_pickle(fb)
        z = np.load(f'{D}/{t}.npz', allow_pickle=True)
        y = z['y'].astype(int)
        F = z['F'].astype(int)
        N, C = z['N'], z['C']
        H = S['H']
        P = S['P']
        lab = {g: j for j, g in enumerate(P)}
        R = {o['f']: {} for o in S['O']}
        GG = [int(x) for x in os.environ.get('GG', '').split(',') if x]
        cop = dict(S['cop']) if not GG else {}
        if S.get('g6a'):
            i6 = np.where(y == 6)[0]
            one = set(pd.read_pickle('out/g6v_single.pkl').get(t, []))
            s6 = pd.Series(F[i6])
            c6 = s6.groupby(s6).cumcount().values
            n6 = s6.map(s6.value_counts()).values
            F = F.copy()
            F[i6[(c6 >= n6 / 2) & ~s6.isin(one).values]] = -99999
        for g in GG:
            if g not in P:
                continue
            k = (y == g) & ~np.isin(F, H) & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)))
            fv, fn = np.unique(F[k], return_counts=True)
            fv = fv[fn >= 150]
            c = np.where(k & np.isin(F, fv))[0]
            cop[g] = (np.sort(np.random.RandomState(7).permutation(c)[:8000]), fv, c)
        for g, (c0, fv, c) in cop.items():
            t0 = time.time()
            ok = (
                (y == g)
                & ~np.isin(F, H)
                & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)) | ((F >= 30) & (F < 100)))
            )
            fs, fn = np.unique(F[ok], return_counts=True)
            fs = fs[fn >= 150]
            q = np.where(ok & np.isin(F, fs))[0]
            rs = np.random.RandomState(int(t[1:]) + g)
            q = np.concatenate(
                [
                    rs.permutation(v)[:1200]
                    for v in np.split(
                        q[np.argsort(F[q], kind='stable')],
                        np.cumsum(np.unique(F[q], return_counts=True)[1])[:-1],
                    )
                ]
            )
            net, u, fo = FN.train(N[q], C[q], F[q], seed=int(t[1:]) + int(os.environ.get('SEEDN', '0')))
            E0 = FN.embed(net, N[c0], C[c0])
            m0, s0 = E0.mean(1, keepdims=True), E0.std(1, keepdims=True) + 1e-6
            ek = FN.embed(net, N[c], C[c])
            X0 = ((E0 - m0) / s0).astype(np.float32)
            Xc = ((ek - m0) / s0).astype(np.float32)
            Fc = F[c]
            pr = []
            q0 = FN.ratios(net, N[c0], C[c0])
            for m in range(FN.M):
                h = u[fo == m]
                k = np.isin(Fc, h)
                pr.append(prior(X0[m], Xc[m][k], Fc[k]))
            for o in S['O']:
                lc = np.log(o['cn'] / o['cn'].sum())
                w0 = np.exp(nm(o['Lt'] + lc))[:, lab[g]]
                a = FN.embed(net, N[np.r_[o['te'], o['ev']]], C[np.r_[o['te'], o['ev']]])
                a = ((a - m0) / s0).astype(np.float32)
                nt = len(o['te'])
                rest = np.setdiff1d(np.where((y == g) & (F == o['f']))[0], o['ev'])
                xr = ((FN.embed(net, N[rest], C[rest]) - m0) / s0).astype(np.float32)
                own = o['yt'] == g
                r = {}
                if w0.sum() < 10:
                    continue
                for m in range(FN.M):
                    mu, P1 = pr[m][:2]
                    for nme, b in (
                        ('net', solve(X0[m], a[m, :nt], w0, mu, P1)),
                        ('net2', solve(X0[m], a[m, :nt], w0, mu, P1 / 2)),
                        (
                            'netknown',
                            newton(X0[m], a[m, :nt][own].mean(0), float(own.sum()), P1, mu, mu * 0, it=6),
                        ),
                        ('netfit', newton(X0[m], xr[m].mean(0), float(len(rest)), P1, mu, mu * 0, it=6)),
                    ):
                        v, v0 = r.get(nme, (0, 0))
                        nz = norm(X0[m], b)
                        r[nme] = (v + (a[m, nt:] @ b - nz) / FN.M, v0 + (X0[m] @ b - nz) / FN.M)
                ii = np.r_[o['te'], o['ev']]
                qa = FN.ratios(net, N[ii], C[ii])
                for rh in RHO:
                    v = [mixfit(qa[m, :nt], w0, qa[m, nt:], q0[m], rh) for m in range(FN.M)]
                    r[f'mix{rh}'] = (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0))
                for k_, v in r.items():
                    R[o['f']][k_, g] = (v[0].astype(np.float32), v[1].astype(np.float32))
            print(
                t,
                'G%d' % g,
                'fits',
                len(u),
                'rows',
                len(q),
                'held-out gain per row %.4f nats, steps %d of %d, %.0fs' % (-net.info[0], *net.info[1:]),
                '| prior sd',
                [round(p[2], 2) for p in pr],
                'true share',
                [round(p[3], 2) for p in pr],
                '| all %.0fs' % (time.time() - t0),
                flush=True,
            )
        pd.to_pickle(
            dict(
                t=t, P=P, O=[dict(f=o['f'], ye=o['ye'], Le=o['Le'], cn=o['cn'], R=R[o['f']]) for o in S['O']]
            ),
            f'{OD}/{out}_{t}.pkl',
        )


def wauc(s, p, w):
    o = np.argsort(s, kind='mergesort')
    s, p, w = s[o], p[o], w[o]
    n = np.where(p, 0, w)
    c = np.cumsum(n) - n / 2
    return (c[p] * w[p]).sum() / w[p].sum() / n.sum()


SP = {
    'trees .5': {'tree': 0.5},
    'present (3: .3+.2, 8: .5+.2)': None,
    'sim best .3+.4': {'tree': 0.3, 'p1.0': 0.4},
    'net .5': {'net': 0.5},
    'net 1': {'net': 1.0},
    'net2 .7': {'net2': 0.7},
    'net .4 tree .3': {'net': 0.4, 'tree': 0.3},
    'net .4 p .3': {'net': 0.4, 'p1.0': 0.3},
    'net .3 tree .3 p .3': {'net': 0.3, 'tree': 0.3, 'p1.0': 0.3},
    'net .5 tree .3 p .3': {'net': 0.5, 'tree': 0.3, 'p1.0': 0.3},
    'net .2 tree .4 p .2': {'net': 0.2, 'tree': 0.4, 'p1.0': 0.2},
    'net labels known 1': {'netknown': 1.0},
    'net all rows of the fit 1': {'netfit': 1.0},
    'net all rows .7': {'netfit': 0.7},
    'linear all rows .7': {'fit': 0.7},
}


def show(out, tables=None):
    W = []
    for f in sorted(glob.glob(f'{OD}/{out}_T*.pkl')):
        t = re.search(r'_(T[0-9]+)\.pkl', f)[1]
        if tables and t not in tables:
            continue
        Z = pd.read_pickle(f)
        V = {z['f']: z for z in pd.read_pickle(f'{OD}/v1_{t}.pkl')}
        P = Z['P']
        lab = {g: j for j, g in enumerate(P)}
        for o in Z['O']:
            v = V.get(o['f'])
            if v is None or not np.array_equal(v['ye'], o['ye']):
                print(t, o['f'], 'rows differ')
                continue
            ye = o['ye'].astype(int)
            lc = np.log(o['cn'] / o['cn'].sum())
            we = np.array([o['cn'][lab[g]] / (ye == g).sum() for g in ye])
            R = dict(v['R'])
            R.update(o['R'])
            L0 = o['Le'].astype(float)

            def au(L, g):
                A = L + lc
                j = lab[g]
                s = A[:, j] - np.logaddexp.reduce(np.delete(A, j, 1), 1)
                return wauc(s, ye == g, we)

            b0 = {g: au(L0, g) for g in P}
            for g in (3, 8):
                if ('net', g) not in R:
                    continue
                for nme, sp in SP.items():
                    sp = sp or ({'tree': 0.3, 'p1.0': 0.2} if g == 3 else {'tree': 0.5, 'p1.0': 0.2})
                    r = 0
                    for k, s in sp.items():
                        x, x0 = R[k, g]
                        r = (
                            r
                            + s * x.astype(float)
                            - (
                                np.log(np.mean(np.exp((s * x0.astype(float)).clip(-20, 20))))
                                if x0 is not None and k == 'tree'
                                else 0
                            )
                        )
                    L = L0.copy()
                    L[:, lab[g]] += r
                    W.append((t, o['f'], g, nme, 500 * sum(au(L, h) - b0[h] for h in P)))
    W = pd.DataFrame(W, columns='t f g spec gain'.split())
    X = W.groupby(['spec', 'g']).gain.mean().unstack().reindex(list(SP))
    X['n3'] = W[W.g == 3].groupby('spec').size()
    X['n8'] = W[W.g == 8].groupby('spec').size()
    print(X.round(2).to_string())
    q = W[W.spec != 'x'].pivot_table(index=['t', 'f', 'g'], columns='spec', values='gain')
    p = 'present (3: .3+.2, 8: .5+.2)'
    d = q.sub(q[p], axis=0)
    for g in (3, 8):
        e = d.xs(g, level='g') if g in d.index.get_level_values('g') else None
        e is not None and print(
            'G%d against the present correction:' % g,
            {
                k: f'{e[k].mean():+.2f}±{e[k].groupby(level="t").mean().std()/max(e.index.get_level_values("t").nunique(),1)**.5:.2f}'
                for k in list(SP)
                if k.startswith('net') or k.startswith('sim')
            },
        )


if __name__ == '__main__':
    if _a[0] == 'run':
        run(_a[1].split(','), _a[2])
    else:
        show(_a[1], _a[2].split(',') if len(_a) > 2 else None)
