"""Which stored recipe of a generator fits the real rows of the test best?   Statistics (spread, middle, tails, correlation, shares of the levels, dependence between columns) of the test rows weighted with the posterior of the generator, and of its labelled rows,
against the same statistics of every simulated fit of a recipe (as many rows as in the test); log likelihood with a pooled covariance.      python out/g3cmp.py RUN COMPO G TABLES SRC [SRC ..]      SRC = folder:key"""

import sys, os

a = sys.argv[1:]
sys.argv = ['x']
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import warnings

warnings.filterwarnings('ignore')
from common_i import *
from rawnb import setup, parts
from gcheck import rows
import glob, re
from joblib import Parallel, delayed

RUN, CO, g, TB, SR = a[0], a[1], int(a[2]), a[3].split(',') if a[3] != 'all' else TABLES, a[4:]
NB = 6


def one(t):
    import warnings

    warnings.filterwarnings('ignore')
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
    H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
    tr, te, D, fe, num, cat, X_, isn, h = setup(t)
    nT = len(te)
    n = np.r_[nT - float(K['S']), np.asarray(K['n'], float)]
    lb = tr[tr.label == f'G{g}']
    if n[g] < 20 and not len(lb):
        return None
    L = pd.DataFrame(np.asarray(H[1], float), index=H[0]).loc['test']
    L = L[~L.index.duplicated()].reindex(te.row_id.values).values
    q = L + np.log(np.maximum(n, 1e-3) / n.sum())
    w = np.exp(q - np.logaddexp.reduce(q, 1)[:, None])[:, g]
    RN, RC = parts(D[fe], fe, isn, num, cat, D)
    RC = RC.astype(int)
    so = [np.sort(RN[:, j]) for j in range(RN.shape[1])]
    rk = lambda X: (
        np.column_stack(
            [
                (np.searchsorted(s, X[:, j], 'left') + np.searchsorted(s, X[:, j], 'right')) / 2 / len(s)
                for j, s in enumerate(so)
            ]
        )
        if RN.shape[1]
        else np.zeros((len(X), 0))
    )
    RU = rk(RN)
    cs = [int(RC[:, j].max()) + 3 for j in range(RC.shape[1])]
    R0 = np.corrcoef(RU.T) if RU.shape[1] > 1 else None
    bn = lambda U: np.minimum((U * NB).astype(int), NB - 1)
    dep = []

    def mi(x, y, kx, ky, w):
        T = np.bincount(np.minimum(x, kx - 1) * ky + np.minimum(y, ky - 1), w, minlength=kx * ky).reshape(
            kx, ky
        )
        T = T / T.sum()
        e = T.sum(1, keepdims=True) * T.sum(0)
        m = T > 0
        return (T[m] * np.log(T[m] / e[m])).sum()

    BR = bn(RU)
    o1 = np.ones(len(RU))
    dn, dc = RU.shape[1], RC.shape[1]
    for i in range(dc):
        for j in range(i):
            dep.append((mi(RC[:, i], RC[:, j], cs[i], cs[j], o1), 'cc', i, j))
        for j in range(dn):
            dep.append((mi(RC[:, i], BR[:, j], cs[i], NB, o1), 'cn', i, j))
    dep = sorted(dep, reverse=True)[:12]

    def st(U, C, w):
        w = w / w.sum()
        o = {}
        if dn:
            m = (w[:, None] * U).sum(0)
            s = np.sqrt((w[:, None] * (U - m) ** 2).sum(0))
            o['spread'] = (s / RU.std(0)).mean()
            o['tail10'] = (w[:, None] * ((U < 0.1) | (U > 0.9))).sum(0).mean()
            o['mid'] = (w[:, None] * ((U > 0.4) & (U < 0.6))).sum(0).mean()
            o['shift'] = np.abs(m - RU.mean(0)).mean()
        if dn > 1:
            Z = (U - m) / np.maximum(s, 1e-6)
            R = (Z * w[:, None]).T @ Z
            iu = np.triu_indices(dn, 1)
            b = np.abs(R0[iu]) > 0.3
            if b.sum():
                o['corr'] = (R[iu][b] * np.sign(R0[iu][b])).mean() / np.abs(R0[iu][b]).mean()
        if dc:
            e = []
            mx = []
            for j in range(dc):
                p = np.bincount(np.minimum(C[:, j], cs[j] - 1), w, minlength=cs[j])
                q = np.bincount(RC[:, j], minlength=cs[j]) / len(RC)
                e.append(-(p[p > 0] * np.log(p[p > 0])).sum() + (q[q > 0] * np.log(q[q > 0])).sum())
                mx.append(p.max() - q.max())
            o['entropy'] = np.mean(e)
            o['top level'] = np.mean(mx)
        if len(dep):
            B = bn(U)
            o['dep'] = np.sum(
                [
                    mi(C[:, i], C[:, j], cs[i], cs[j], w) if k == 'cc' else mi(C[:, i], B[:, j], cs[i], NB, w)
                    for _, k, i, j in dep
                ]
            ) / np.sum([x[0] for x in dep])
        return o

    P = {}
    for s in SR:
        d, m = s.split(':')
        v = []
        for f in sorted(glob.glob(f'{d}/{t}_f*.pkl')):
            k = int(re.search(r'_f(\d+)', f)[1])
            if not (1000 <= k < 1100 or 425 <= k < 500):
                continue
            z = rows(t, k, d)
            if m in z and len(z[m]) >= 300:
                x, y = parts(z[m][fe], fe, isn, num, cat, D)
                v.append((rk(x), y.astype(int)))
        if len(v) >= int(os.environ.get('MINF', '8')):
            P[s] = v[:40]
    if len(P) < len(SR):
        return None
    XN, XC = parts(te[fe], fe, isn, num, cat, D)
    T = []
    if n[g] >= 20:
        T.append(('test', st(rk(XN), XC.astype(int), w), w.sum() ** 2 / (w**2).sum()))
    if len(lb):
        x, y = parts(lb[fe], fe, isn, num, cat, D)
        T.append(('labelled', st(rk(x), y.astype(int), np.ones(len(lb))), len(lb)))
    rs = np.random.RandomState(0)
    o = []
    for nme, x, ne in T:
        S = {}
        for s, v in P.items():
            u = []
            for U, C in v:
                for _ in range(3):
                    j = rs.permutation(len(U))[: int(max(min(ne, len(U)), 15))]
                    u.append(st(U[j], C[j], np.ones(len(j))))
            S[s] = pd.DataFrame(u)
        c = list(x)
        W = np.mean([np.cov(S[s][c].values.T) for s in S], 0)
        W = 0.7 * W + 0.3 * np.diag(np.diag(W)) + 1e-9 * np.eye(len(c))
        W = np.linalg.inv(W)
        xv = np.array([x[k] for k in c])
        r = {}
        for s in S:
            d = xv - S[s][c].mean().values
            r[s] = -0.5 * d @ W @ d
        o.append(
            dict(
                t=t,
                h=h,
                what=nme,
                n=int(ne),
                **r,
                **{
                    f'z{i} {k}': (x[k] - S[s][k].mean()) / S[s][k].std()
                    for i, s in enumerate(S)
                    for k in ('spread', 'entropy', 'corr', 'dep')
                    if k in x
                },
            )
        )
    return o


R = pd.DataFrame(
    sum([x for x in Parallel(int(os.environ.get('W', 5)))(delayed(one)(t) for t in TB) if x], [])
).sort_values(['what', 'h'])
z = [c for c in R if c[0] == 'z' and c[1].isdigit()]
R[SR] = R[SR].sub(R[SR[0]], axis=0) if len(SR) > 1 else R[SR]
print(R[['t', 'h', 'what', 'n'] + SR + z].round(1).to_string(index=False))
print(R.groupby('what')[SR].sum().round(1).to_string())
print(R.groupby('what')[z].mean().round(2).to_string())
