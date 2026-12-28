"""build20 evaluation once more, but only on the labelled pairs whose generator really occurs in the test set (the others are not scored on the leaderboard and punish the composition step unfairly).
att_s: attribution against the test rows weighted with their probability of being synthetic (calibrated posterior) instead of the old pipeline weights"""

import sys
from build20 import *
from lbsim import wauc


def em(L, n=1500):
    E = np.exp(L - L.max(1, keepdims=True))
    p = np.r_[0.78, np.full(9, 0.22 / 9)]
    for _ in range(n):
        R = E * p
        R /= R.sum(1, keepdims=True)
        p = R.mean(0)
    R = E * p
    return p, R / R.sum(1, keepdims=True)


def ev(t, ix, syn, G, R):
    tr = load(t)[0]
    lab = tr.set_index('row_id').label
    part = ix.get_level_values(0).values
    l = lab.reindex(ix.get_level_values(1)[part == 'L']).values
    r = []
    Q, H = part == 'test', part == 'H'
    for g in dict.fromkeys(l):
        x = np.where(part == 'L')[0][l == g]
        j = int(g[1])
        f = lambda s, wn: wauc(
            np.r_[s[x], s[Q]], np.r_[np.ones(len(x)), np.zeros(Q.sum())], np.r_[np.zeros(len(x)), wn]
        )
        r.append(
            (
                t,
                g,
                R[:, j].sum(),
                ra(np.r_[np.ones(len(x)), np.zeros(H.sum())], np.r_[syn[x], syn[H]]),
                f(syn, R[:, 0]),
                f(G[:, j - 1], 1 - R[:, 0] - R[:, j]),
            )
        )
    return r


if __name__ == '__main__':
    C, cp, B = pd.read_pickle('out/build20.pkl')
    O = {}
    for t in TABLES:
        Z, L0 = C[t]
        ix = Z.index
        q = ix.get_level_values(0) == 'test'
        L = L0.copy()
        L[:, [1, 2, 4]] += 0.5 * B[t][:, None]
        p, R = em(L[q])
        for nm, (LL, pp) in {
            'calibrated': (L0, None),
            '+ evidence': (L, None),
            '+ evidence + EM shares, floor .03': (L, (p, 0.03)),
            '+ evidence + EM shares, floor .10': (L, (p, 0.1)),
            '+ evidence + EM shares, floor .01': (L, (p, 0.01)),
        }.items():
            D = LL - LL[:, :1]
            if pp is None:
                syn = np.log(np.exp(D[:, 1:].clip(-40, 40)).sum(1))
                G = att_score(LL, np.full(10, 0.1), 0.03)
            else:
                s = pp[0][1:] / pp[0][1:].sum()
                w = np.maximum(s * 9, pp[1] * 9)
                syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * w).sum(1))
                G = att_score(LL, pp[0], pp[1])
            O.setdefault(nm, []).extend(ev(t, ix, syn, G, R))
    base = None
    for nm, r in O.items():
        D = pd.DataFrame(r, columns=['t', 'g', 'n', 'det', 'det_t', 'att_s'])
        base = D if base is None else base
        for lo, tx in ((-1, 'all 40'), (8, 'present')):
            k = D.n > lo
            d = D[k][['det', 'det_t', 'att_s']] - base[k][['det', 'det_t', 'att_s']]
            print(
                f'{nm:36s} {tx:8s} {k.sum():3d} pairs det {D[k].det.mean():.4f} ({d.det.mean():+.4f}) det_test {D[k].det_t.mean():.4f} ({d.det_t.mean():+.4f}) att {D[k].att_s.mean():.4f} ({d.att_s.mean():+.4f} +- {d.att_s.std()/k.sum()**.5:.4f})'
            )
