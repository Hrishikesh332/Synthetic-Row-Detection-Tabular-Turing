"""Expected leaderboard score of any submission file under the calibrated posterior of the current best blend, for two readings of the attribution part:
(a) a generator's rows against the other synthetic rows of the table, (b) against all other rows of the table (real rows included)."""

import sys
from compo2 import *
from common_i import *
from joblib import Parallel, delayed


def post(t):
    C, cp, B = pd.read_pickle('out/build20.pkl')
    Z, L = C[t]
    q = Z.index.get_level_values(0) == 'test'
    L = L[q].copy()
    L[:, [1, 2, 4]] += 0.5 * B[t][q][:, None]
    E = np.exp(L - L.max(1, keepdims=True))
    p = np.r_[0.78, np.full(9, 0.22 / 9)]
    for _ in range(1500):
        R = E * p
        R /= R.sum(1, keepdims=True)
        p = R.mean(0)
    R = E * p
    return Z.index.get_level_values(1).values[q], R / R.sum(1, keepdims=True)


def wauc(s, wp, wn):
    o = np.argsort(s, kind='mergesort')
    s, wp, wn = s[o], wp[o], wn[o]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


def one(t, files, minn=12):
    rid, R = post(t)
    r = []
    for f in files:
        S = SUB[f].loc[rid]
        for g in range(1, 10):
            if R[:, g].sum() < minn:
                continue
            oth = R[:, 1:].sum(1) - R[:, g]
            r.append(
                (
                    f,
                    t,
                    g,
                    R[:, g].sum(),
                    wauc(S.synthetic.values, R[:, g], R[:, 0]),
                    wauc(S[f'G{g}'].values, R[:, g], oth),
                    wauc(S[f'G{g}'].values, R[:, g], oth + R[:, 0]),
                )
            )
    return r


LB = {
    'sub_v7': 0.908,
    'sub_v8': 0.906,
    'sub_v9': 0.904,
    'sub_v10': 0.907,
    'sub_v12': 0.917,
    'sub_v13': 0.920,
    'sub_v14': 0.918,
    'sub_v15': 0.920,
    'sub_v17': 0.922,
    'sub_v18': 0.922,
    'sub_v19a': 0.959,
}
fs = [f for f in LB if os.path.exists(ROOT / f'submissions/{f}.csv')]
SUB = {f: pd.read_csv(ROOT / f'submissions/{f}.csv').set_index('row_id') for f in fs}
if __name__ == '__main__':
    r = [x for q in Parallel(3)(delayed(one)(t, fs) for t in TABLES) for x in q]
    D = pd.DataFrame(r, columns=['f', 't', 'g', 'n', 'det', 'att', 'att_all'])
    D.to_pickle('out/lbsim.pkl')
    for f in fs:
        d = D[D.f == f]
        print(
            f'{f:9s} LB {LB[f]:.3f} | expected det {d.det.mean():.4f} att {d.att.mean():.4f} -> {(d.det.mean()+d.att.mean())/2:.4f} | attribution against all rows {d.att_all.mean():.4f} -> {(d.det.mean()+d.att_all.mean())/2:.4f} | pairs {len(d)}'
        )
