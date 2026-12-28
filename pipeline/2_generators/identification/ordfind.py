"""Visiting order of the columns in one fit of a donor chain (G1, G4), found by maximum likelihood on the rows themselves (statistics only, no seeds).
class Find: scores S(column | set of earlier columns) are computed with the kernels of dgf.py and kept; adjacent swaps and single moves from several starts"""

from dgl import *
from common_i import load
from prod import halves, hid_n


class Find:
    def __init__(
        s, XR, XQ, isn, m, kind='1', w=None, seed=0, width=0, NB=4, TR=12, NC=8, leafs=(10, 12, 14), l20=20
    ):
        s.P = Prep(XR, XQ, isn)
        s.m = m
        s.kind = kind
        s.C = {}
        s.rs = np.random.RandomState(seed)
        s.wd = width
        s.kw = dict(
            NB=1 if kind == '4' else NB,
            TR=1 if kind == '4' else TR,
            NC=NC * 4 if kind == '4' else 1,
            leafs=leafs,
            l20=l20,
        )
        s.d = s.P.d
        s.w = np.ones(s.P.n) if w is None else np.asarray(w, float)
        s.base = np.zeros(s.P.n)
        s.ne = 0

    def s_(s, j, pre):
        k = (j, frozenset(pre))
        if not k[1]:
            return np.zeros(s.P.n)
        if k not in s.C:
            s.C[k] = s.P.col(j, list(pre), s.m, s.rs, **s.kw)[s.kind][:, s.wd].astype(np.float32)
            s.ne += 1
        return s.C[k]

    def T(s, o):
        return sum(s.s_(o[q], o[:q]) for q in range(s.d))

    def L(s, T):
        return np.log(np.maximum(1 - s.w + s.w * np.exp(np.clip(T - s.base, -40, 40)), 1e-12)).sum()

    def climb(s, o, sweeps=30, moves=True):
        o = list(o)
        T = s.T(o)
        L = s.L(T)
        for _ in range(sweeps):
            ch = False
            for q in list(range(s.d - 1)) + list(range(s.d - 3, -1, -1)):
                a, b = o[q], o[q + 1]
                pre = o[:q]
                D = s.s_(b, pre) + s.s_(a, pre + [b]) - s.s_(a, pre) - s.s_(b, pre + [a])
                L2 = s.L(T + D)
                if L2 > L + 1e-6:
                    o[q], o[q + 1] = b, a
                    T = T + D
                    L = L2
                    ch = True
            if not ch:
                break
        if moves:
            for _ in range(2):
                ch = False
                for c in list(s.rs.permutation(s.d)):
                    r = [x for x in o if x != c]
                    best = (L, None, T)
                    t_ = None
                    for q in range(s.d):
                        p = r[:q] + [int(c)] + r[q:]
                        t_ = s.T(p)
                        l = s.L(t_)
                        if l > best[0] + 1e-6:
                            best = (l, p, t_)
                    if best[1] is not None:
                        L, o, T = best
                        o = list(o)
                        ch = True
                if not ch:
                    break
        return o, L, T


def data(t, k, A=None):
    """reference of the split as numbers, encoder for other rows"""
    tr, te, feats, num, cat = load(t)
    feats = [c for c in feats if c in num or c in cat]
    A_, R, _ = halves(t, k, True)
    al = pd.concat([A_, R, tr, te])
    code = {c: {v: i for i, v in enumerate(sorted(al[c].astype(str).unique()))} for c in cat}
    X = lambda D: np.column_stack(
        [
            D[c].values.astype(float) if c in num else D[c].astype(str).map(code[c]).values.astype(float)
            for c in feats
        ]
    )
    return tr, te, feats, num, cat, A_, R, X, np.array([c in num for c in feats])


def labelled(t, g, k, kind, width, starts, seed=0, **kw):
    """order found on half of the labelled rows, gain on the other half; mean over the two halves"""
    t0 = time.time()
    tr, te, feats, num, cat, A, R, X, isn = data(t, k)
    Q = X(tr[tr.label == g])
    rs = np.random.RandomState(seed)
    h = rs.permutation(len(Q)) % 2
    F = Find(X(pd.concat([A, R])), Q, isn, hid_n(t, k, True), kind, seed=seed, width=width, **kw)
    B = np.array([F.T([int(x) for x in rs.permutation(F.d)]) for _ in range(12)])
    av = (lambda M: M + np.log(np.exp(B - M).mean(0)))(B.max(0))
    o = []
    for z in (0, 1):
        F.w = (h == z).astype(float)
        F.base = av
        r = sorted(
            [F.climb([int(x) for x in rs.permutation(F.d)], moves=False) for _ in range(starts)],
            key=lambda x: -x[1],
        )
        q = r[0]
        q = F.climb(q[0])
        g_ = q[2] - av
        o.append(
            (
                g_[h == z].mean(),
                g_[h != z].mean(),
                g_[h != z].std() / (h != z).sum() ** 0.5,
                [feats[i] for i in q[0]],
                [round(float(x[1]), 1) for x in r],
            )
        )
    return t, g, kind, width, o, B.sum(1).std() / len(Q), F.ne, time.time() - t0


if __name__ == '__main__':
    from joblib import Parallel, delayed

    J = [
        (t, g, kd, w)
        for g, kds in (('G1', '1y'), ('G4', '4'))
        for t in sys.argv[1].split(',')
        for kd in kds
        for w in (0, 1)
        if (load(t)[0].label == g).any()
    ]
    for t, g, kd, w, o, sd, ne, s in Parallel(int(os.environ.get('JB', 4)), return_as='generator_unordered')(
        delayed(labelled)(t, g, 1000, kd, w, int(os.environ.get('ST', 4))) for t, g, kd, w in J
    ):
        print(
            t,
            g,
            'density',
            kd,
            'window',
            w,
            '| gain per row on the rows used',
            ' '.join('%.2f' % x[0] for x in o),
            '| on the OTHER rows',
            ' '.join('%.2f+-%.2f' % (x[1], x[2]) for x in o),
            '| spread of random orders %.2f' % sd,
            '| starts',
            o[0][4],
            '| evaluations',
            ne,
            '%.0fs' % s,
            '|',
            ' '.join(o[0][3]),
            '|',
            ' '.join(o[1][3]),
            flush=True,
        )
