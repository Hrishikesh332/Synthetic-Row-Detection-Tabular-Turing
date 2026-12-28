"""is the table size N read off the grids significant?  the joint log likelihood of the best N against the same with random fractions (chance);  python out/nsig.py"""

import sys

sys.argv = ['x']
sys.path.insert(0, '.')
from compo3 import *


def one(t):
    C = cands(t)
    nr = int((load(t)[0].label == 'real').sum())
    te = len(load(t)[1])
    N = np.arange(int(nr / 0.565), int(nr / 0.385))
    S = nr + te - 0.75 * N
    ok = (S / te > 0.145) & (S / te < 0.305) & ((te - S) / N > 0.19) & ((te - S) / N < 0.36)
    N, S = N[ok], S[ok]
    use = [(fr, 1.15 * err + 1e-10) for c, s, fr, err, es, rs, sh, miss in C if not (miss > 0 or sh < 0.7)]
    rs = np.random.RandomState(0)

    def LL(frs):
        L = np.zeros(len(N))
        for (f0, e), fr in zip(use, frs):
            d = np.abs(N * fr - np.round(N * fr)) / N
            L += np.log(0.97 * np.exp(-0.5 * (d / e) ** 2) / (e * 2.507) / N + 0.03)
        return L

    if not use:
        return t, None
    L = LL([f for f, e in use])
    i = L.argmax()
    ch = np.array([LL(rs.rand(len(use))).max() for _ in range(300)])
    tot = np.log(np.exp(L - L.max()).sum()) + L.max()
    w = np.exp(L - L.max())
    w /= w.sum()
    chT = []
    rs = np.random.RandomState(1)
    for _ in range(300):
        x = LL(rs.rand(len(use)))
        chT.append(np.log(np.exp(x - x.max()).sum()) + x.max() - np.log(len(N)))
    return t, (
        len(use),
        len(N),
        int(N[i]),
        float(S[i]),
        float(w[i]),
        float(L[i]),
        float((ch >= L[i]).mean()),
        float(np.quantile(ch, 0.95)),
        float(tot - np.log(len(N))),
        float(np.mean(chT)),
        sum(e * N[i] < 0.1 for f, e in use),
    )


if __name__ == '__main__':
    R = Parallel(4)(delayed(one)(t) for t in TABLES)
    K = pd.read_pickle('out/compo3_w3sub_v27d2.pkl')
    X = pd.DataFrame(
        {t: r for t, r in R if r},
        index=[
            'columns',
            'cands',
            'N',
            'S',
            'weight',
            'LLbest',
            'p chance',
            'chance95',
            'evidence',
            'ev chance',
            'sharp cols',
        ],
    ).T
    X['S used'] = [K[t]['S'] for t in X.index]
    X['Ssd'] = [K[t].get('Ssd', np.nan) for t in X.index]
    print(X.round(3).sort_values('p chance').to_string())
    print('no grids:', [t for t, r in R if not r])
    X.to_pickle('out/nsig.pkl')
