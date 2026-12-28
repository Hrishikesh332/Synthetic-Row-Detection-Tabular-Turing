"""Arithmetic of summary columns (group ari), T36 and T23: one column is a count n, another the standard deviation s of whole numbers -> for a small count only few values of s are possible.
T36 and T23 are built in, the rules of other tables are modules arithNN.py (feats(R, D)).
python arif.py INDIR OUTDIR TABLES FITS      INDIR = exports {table}_{fit}.npz (XR reference rows, XQ scored rows)   -> OUTDIR/{table}_{fit}_a.pkl
Only competition data: grid steps, the relation between listed and true count (prior m | n) and the categories with whole numbers come from released real rows; the category part is fitted on the reference rows XR of the fit alone.
Columns: ari_lr log ratio real / chance, ari_w share of whole numbers in the row's categories, ari_any the same ratio without the category part, ari_c0 / ari_p0 possible for m = n and -log chance, ari_c2 / ari_p2 for m = 2n, ari_mn smallest true count that explains s, ari_n*, ari_s0, ari_res distance to the grid"""

import sys

sys.path.append('research/r1')
import os, numpy as np, pandas as pd

M = np.arange(2, 25)
MN = np.arange(2, 41)


def attain_all(dec, smax, ms):
    from sdlib import attain

    return {int(m): attain(int(m), dec, smax) for m in ms}


class Rule:
    def __init__(s, t):
        from sdlib import Tab, grids, SD, attain

        s.t = t
        s.d = SD[t]
        s.g = grids(t)
        s.dec = s.d['dec']
        s.at = attain
        s.A = {}
        R = Tab(t).R
        n, k, _ = s.dec_(R[s.d['n']].values, R[s.d['s']].values)
        s.smax = int(k.max() * 1.6) + 500
        s.prior(R, n, k)

    def dec_(s, vn, vs):
        n = np.rint((vn - s.g[0]) / s.g[1]).astype(int)
        x = (vs.astype(float) - s.g[2]) / s.g[3]
        k = np.rint(x).astype(int)
        return np.maximum(n, 0), np.maximum(k, 0), np.abs(x - k)

    def cp(s, k, m):
        """possible for m whole numbers (m per row) and chance level in a window of +-15 % around s"""
        c = np.zeros(len(k), bool)
        p = np.ones(len(k))
        k2 = np.minimum(k, s.smax)
        for a in np.unique(m):
            if a < 2 or a > 40:
                continue
            if a not in s.A:
                ok = s.at(int(a), s.dec, s.smax)
                s.A[a] = (ok, np.r_[0, np.cumsum(ok)])
            ok, cs = s.A[a]
            i = np.where(m == a)[0]
            x = k2[i]
            w = np.maximum((x * 0.15).astype(int), 10**s.dec // 4)
            lo = np.maximum(x - w, 1)
            hi = np.maximum(np.minimum(x + w, s.smax), lo)
            c[i] = ok[x] & (k[i] > 0)
            p[i] = (cs[hi + 1] - cs[lo]) / (hi + 1 - lo)
        return c, np.clip(p, 1e-3, 1)

    def table(s, n, k):
        """ratio possible / chance for m = 2..24 and for m = n (n up to 40)"""
        o = []
        for m in M:
            c, p = s.cp(k, np.full(len(k), m))
            o.append(c / p)
        c, p = s.cp(k, n)
        return np.column_stack(o), c, p

    def prior(s, R, n, k):
        """prior of the true count m given the listed count, from released real rows of categories where whole numbers occur"""
        A, c, p = s.table(n, k)
        u = (n >= 2) & (n <= 6) & (k > 0)
        w = np.ones(len(n))
        for a in [x for x in R.columns if R[x].dtype == object]:
            q = pd.Series(c[u]).groupby(R[a].values[u]).agg(['sum', 'size'])
            q = (q['sum'] + 0.5) / (q['size'] + 1)
            w = np.minimum(w, R[a].map(q).fillna(0.5).values)
        s.pi = {}
        for a in range(1, 10):
            i = np.where((w > 0.12) & (k > 0) & ((n == a) if a < 9 else (n >= 9) & (n <= 24)))[0]
            al = np.full(len(M), 0.15)
            if a >= 2 and a < 9:
                al[a - 2] += 4
                al[2 * a - 2] += 0.6
            if a == 9:
                s.pi[9] = None
                continue
            pi = np.r_[al, 0.5]
            pi /= pi.sum()
            L = np.column_stack([A[i], np.ones(len(i))])
            for _ in range(300):
                r = L * pi
                r /= r.sum(1, keepdims=True)
                pi = r.sum(0) + np.r_[al, 0.5]
                pi /= pi.sum()
            s.pi[a] = pi

    def ratio(s, n, k):
        A, c0, p0 = s.table(n, k)
        q = np.ones(len(n))
        for a in range(1, 9):
            i = np.where(n == a)[0]
            q[i] = A[i] @ s.pi[a][:-1] + s.pi[a][-1]
        i = np.where((n >= 9) & (n <= 40))[0]
        q[i] = 0.85 * c0[i] / p0[i] + 0.15
        q[k <= 0] = 1.0
        return q, A, c0, p0


def whole(XR, q, use, isn):
    """share of whole numbers given the categories: logistic main effects, fitted to log(w q + 1 - w) on the reference rows"""
    from scipy.optimize import minimize

    C = [(j, np.unique(XR[:, j])) for j in range(XR.shape[1]) if not isn[j]]
    enc = lambda X: np.hstack([np.ones((len(X), 1))] + [(X[:, [j]] == u[None]).astype(float) for j, u in C])
    Z = enc(XR[use])
    r = q[use]

    def f(b):
        z = Z @ b
        w = 1 / (1 + np.exp(-z))
        L = w * r + 1 - w
        g = (r - 1) * w * (1 - w) / L
        pen = 0.15 * (b[1:] ** 2).sum()
        return -np.log(L).sum() + pen, -(Z.T @ g) + np.r_[0, 0.3 * b[1:]]

    b = minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B').x
    return lambda X: 1 / (1 + np.exp(-enc(X) @ b))


def feats(U, XR, XQ, cols, isn):
    a, b = cols.index(U.d['n']), cols.index(U.d['s'])
    n, k, _ = U.dec_(XR[:, a], XR[:, b])
    q = U.ratio(n, k)[0]
    w = whole(XR, q, (k > 0) & (n >= 1), isn)
    n, k, res = U.dec_(XQ[:, a], XQ[:, b])
    q, A, c0, p0 = U.ratio(n, k)
    W = w(XQ)
    c2, p2 = U.cp(k, 2 * n)
    mn = np.full(len(n), 13.0)
    for m in range(12, 1, -1):
        mn[(A[:, m - 2] > 0) & (k > 0)] = m
    lr = np.log(W * q + 1 - W)
    lr[k <= 0] = 0
    F = dict(
        lr=lr,
        w=W,
        any=np.log(q),
        c0=c0,
        p0=-np.log(p0),
        nc=((k > 0) & (n >= 2) & ~c0) * -np.log(p0),
        c2=c2,
        p2=-np.log(p2),
        mn=mn / 4,
        s0=k <= 0,
        res=np.minimum(res, 0.5) * 2,
        ln=np.log1p(n),
    )
    F.update({f'n{i}': n == i for i in range(6)})
    F['lr1'] = lr * (n <= 1)
    F['lr2'] = lr * (n == 2)
    F['lr3'] = lr * ((n == 3) | (n == 4))
    F['lr5'] = lr * (n >= 5)
    return pd.DataFrame({'ari_' + c: np.asarray(v, np.float32) for c, v in F.items()})


OTHER = {f'T{i:02d}': f'arith{i:02d}' for i in range(1, 39) if os.path.exists(f'arith{i:02d}.py')}


def other(t, fi, fo):
    import importlib
    from sklearn.metrics import roc_auc_score as auc

    z = np.load(fi)
    cols = [str(c) for c in z['cols']]
    isn = z['isnum']
    src = z['src'].astype(str)
    fr = lambda X: pd.DataFrame(
        {c: (X[:, j].astype(float) if isn[j] else X[:, j].astype(int)) for j, c in enumerate(cols)}
    )
    F = importlib.import_module(
        OTHER[t]
        + (
            os.environ.get('ARIS', '')
            if os.path.exists(OTHER[t] + os.environ.get('ARIS', '') + '.py')
            else ''
        )
    ).feats(fr(z['XR']), fr(z['XQ']))
    F.columns = ['ari_' + c for c in F.columns]
    F = F.astype(np.float16)
    pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src)}, fo + '.tmp')
    os.replace(fo + '.tmp', fo)
    d = -F.iloc[:, 0].values.astype(float)
    re = np.isin(src, ['H'] if (src == 'H').any() else ['A'])
    return f'{os.path.basename(fo)} reference {len(z["XR"])} ' + (
        ' '.join(
            f'{a}:{auc(np.r_[np.zeros(re.sum()),np.ones((src==a).sum())],np.r_[d[re],d[src==a]]):.3f}'
            for a in dict.fromkeys(src)
            if a not in ('test', 'A', 'H', 'L')
        )
        if re.any()
        else ''
    )


if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score as auc

    I, O, T, KS = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
    os.makedirs(O, exist_ok=True)
    for t in T:
        if t in OTHER:
            import importlib
            from joblib import Parallel, delayed

            J = [
                (t, f'{I}/{t}_{k}.npz', f'{O}/{t}_{k}_a.pkl')
                for k in KS
                if os.path.exists(f'{I}/{t}_{k}.npz') and not os.path.exists(f'{O}/{t}_{k}_a.pkl')
            ]
            [
                print(x, flush=True)
                for x in Parallel(int(os.environ.get('W', 3)))(delayed(other)(*j) for j in J)
            ]
            continue
        U = Rule(t)
        print(
            t, 'grid', U.g, 'prior m=n', {a: round(float(U.pi[a][a - 2]), 2) for a in range(2, 9)}, flush=True
        )
        for k in KS:
            fi, fo = f'{I}/{t}_{k}.npz', f'{O}/{t}_{k}_a.pkl'
            if not os.path.exists(fi) or os.path.exists(fo):
                continue
            z = np.load(fi)
            cols = [str(c) for c in z['cols']]
            src = z['src'].astype(str)
            F = feats(U, z['XR'], z['XQ'], cols, z['isnum']).astype(np.float16)
            pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src)}, fo + '.tmp')
            os.replace(fo + '.tmp', fo)
            d = -F.ari_lr.values.astype(float)
            re = np.isin(src, ['H'] if (src == 'H').any() else ['A'])
            print(
                t,
                k,
                'reference',
                len(z['XR']),
                (
                    ' '.join(
                        f'{a}:{auc(np.r_[np.zeros(re.sum()),np.ones((src==a).sum())],np.r_[d[re],d[src==a]]):.3f}'
                        for a in dict.fromkeys(src)
                        if a not in ('test', 'A', 'H', 'L')
                    )
                    if re.any()
                    else ''
                ),
                'real mean %.2f' % -d[re].mean() if re.any() else '',
                flush=True,
            )
