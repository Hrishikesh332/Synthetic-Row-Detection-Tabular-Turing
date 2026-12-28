"""safety weight of absent generators in the final formula (mix3.py, FLD detection, FLA attribution): expected score under the posterior with the count rule and AUC of the labelled rows against the weighted test rows
python out/floors.py RUN"""

import sys

sys.path.insert(0, '.')
r = sys.argv[1]
sys.argv = ['x']
from common_i import *
from mix3 import att3

D = pd.read_pickle(f'out/build21_d24{r}.pkl')
A = pd.read_pickle(f'out/build21_a24{r}.pkl')
H = pd.read_pickle(f'out/build21_h24{r}.pkl')
K = pd.read_pickle(f'out/compo3_w3{r}.pkl')


def wauc(s, wp, wn):
    o = np.argsort(s, kind='mergesort')
    s, wp, wn = s[o], wp[o], wn[o]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


nz = lambda L: L - np.logaddexp.reduce(L, 1)[:, None]
LB = {t: load(t)[0] for t in D}
NP = sum(np.asarray(K[t]['pres'], float).sum() for t in D)
for fd, fa in ((0.02, 0.02), (0.01, 0.01), (0.005, 0.005), (0.001, 0.001), (0.0001, 0.0001), (0.05, 0.05)):
    e = [0, 0]
    lab = []
    for t in D:
        ix, L = D[t][:2]
        g = lambda X: (lambda h: h[~h.index.duplicated()].reindex(ix).values)(
            pd.DataFrame(np.asarray(X[t][1], float), index=X[t][0])
        )
        L = nz(np.asarray(L, float))
        a, h = nz(g(A)), nz(g(H))
        k = ix.get_level_values(0).values == 'test'
        k &= ~ix.duplicated()
        pr = np.asarray(K[t]['pres'], float)
        n = np.asarray(K[t]['n'], float)
        T = k.sum()
        p = np.maximum(np.r_[T - n.sum(), n] / T, 1e-5)
        p /= p.sum()
        w = np.r_[T - n.sum(), n] / T
        P = np.exp(h[k] + np.log(np.maximum(w, 1e-9)))
        P /= P.sum(1, keepdims=True)
        d = np.log((np.exp((L[:, 1:] - L[:, :1]).clip(-40, 40)) * np.maximum(pr, fd)).sum(1))
        W = att3(a, p, fa)
        for j in range(9):
            if pr[j] < 0.3:
                continue
            e[0] += pr[j] * (1 - wauc(d[k], P[:, j + 1], P[:, 0]))
            e[1] += pr[j] * (1 - wauc(W[k][:, j], P[:, j + 1], P[:, 1:].sum(1) - P[:, j + 1]))
        z = LB[t]
        z = z[z.label != 'real']
        m = dict(zip(z.row_id.astype(str), z.label.astype(str)))
        rid = ix.get_level_values(1).values.astype(str)
        y = np.array([m.get(x, '') for x in rid])
        for c in sorted(set(y) - {''}):
            j = int(c[1]) - 1
            q = (y == c) & ~k & ~ix.duplicated()
            s = np.r_[d[q], d[k]]
            o = np.zeros(q.sum())
            one = np.ones(q.sum())
            u = wauc(s, np.r_[one, 0 * P[:, 0]], np.r_[o, P[:, 0]])
            s = np.r_[W[q][:, j], W[k][:, j]]
            v = wauc(s, np.r_[one, 0 * P[:, 0]], np.r_[o, P[:, 1:].sum(1) - P[:, j + 1]])
            lab.append((u, v))
    lab = np.array(lab)
    print(
        f'floors {fd:g}: expected loss detection {500*e[0]/NP:.3f} attribution {500*e[1]/NP:.3f} (thousandths) | labelled pairs {len(lab)} detection {lab[:,0].mean():.5f} attribution {lab[:,1].mean():.5f}'
    )
