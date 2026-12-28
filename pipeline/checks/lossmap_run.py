"""what is still lost, by table, generator and pair, from the calibrated posterior of a finished run: python out/lossmap.py RUN [TABLE,..]   (thousandths of the score)"""

import sys

sys.path.insert(0, '.')
from common_i import *

r = sys.argv[1]
D = pd.read_pickle(f'out/build21_d24{r}.pkl')
A = pd.read_pickle(f'out/build21_a24{r}.pkl')
H = pd.read_pickle(f'out/build21_h24{r}.pkl')
K = pd.read_pickle(f'out/compo3_w3{r}.pkl')
ts = sys.argv[2].split(',') if len(sys.argv) > 2 else list(D)


def wauc(s, wp, wn):
    o = np.argsort(s, kind='mergesort')
    s, wp, wn = s[o], wp[o], wn[o]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


o = []
NP = sum(np.asarray(K[t]['pres'], float).sum() for t in D)
for t in D:
    ix, L = D[t][:2]
    k = ix.get_level_values(0).values == 'test'
    L = np.asarray(L)[k]
    f = lambda X: (lambda h: h[~h.index.duplicated()].reindex(ix).values[k])(
        pd.DataFrame(X[t][1], index=X[t][0])
    )
    h = f(H)
    a = f(A)
    pr = np.asarray(K[t]['pres'], float)
    n = np.asarray(K[t]['n'], float)
    S = max(n.sum(), 1)
    T = k.sum()
    w = np.r_[(T - S) / T, n / T]
    P = np.exp(h - h.max(1, keepdims=True)) * w
    P /= P.sum(1, keepdims=True)
    L = L - np.logaddexp.reduce(L, 1)[:, None]
    syn = np.log((np.exp((L[:, 1:] - L[:, :1]).clip(-40, 40)) * np.maximum(pr, 0.02)).sum(1))
    W = a[:, 1:] + np.log(np.maximum(n / S, 0.002))
    for g in range(1, 10):
        if pr[g - 1] < 0.3 or P[:, g].sum() < 3:
            continue
        o.append((t, g, 0, 500 * pr[g - 1] * (1 - wauc(syn, P[:, g], P[:, 0])) / NP))
        s = W[:, g - 1] - np.logaddexp.reduce(np.delete(W, g - 1, 1), 1)
        tot = P[:, 1:].sum() - P[:, g].sum()
        for j in range(1, 10):
            if j != g and P[:, j].sum() > 0.5:
                o.append(
                    (t, g, j, 500 * pr[g - 1] * (1 - wauc(s, P[:, g], P[:, j])) * P[:, j].sum() / tot / NP)
                )
O = pd.DataFrame(o, columns=['t', 'g', 'h', 'l'])
O.to_pickle(f'out/lossmap_{r}.pkl')
q = O[O.t.isin(ts)]
print(
    'real against', q[q.h == 0].groupby('g').l.sum().round(2).to_dict(), 'sum', round(q[q.h == 0].l.sum(), 2)
)
p = q[q.h > 0].copy()
p['p'] = [f'{min(a,b)}-{max(a,b)}' for a, b in zip(p.g, p.h)]
print(
    'pairs',
    p.groupby('p').l.sum().sort_values(ascending=False).round(2).head(20).to_dict(),
    'sum',
    round(p.l.sum(), 2),
)
m = pd.concat([q[q.h == 0].assign(p=[f'R-{g}' for g in q[q.h == 0].g]), p])
X = m.pivot_table(index='t', columns='p', values='l', aggfunc='sum').fillna(0)
X['all'] = X.sum(1)
c = X.sum().sort_values(ascending=False).index[:18]
print(X.sort_values('all', ascending=False)[c].head(24).round(2).to_string())
