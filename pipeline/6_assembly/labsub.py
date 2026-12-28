"""Labelled pairs of some tables in several assemblies (runs d24X / a24X made by asm24.sh or var24.sh): detection from d24X, attribution from a24X, neutral weights of the test rows from the run REF.
python out/labsub.py TABLES REF X [X ..]"""

import sys

sys.path.insert(0, '.')
from common_i import *


def wauc(s, wp, wn):
    o = np.argsort(s, kind='mergesort')
    s, wp, wn = s[o], wp[o], wn[o]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


T = sys.argv[1].split(',')
REF = pd.read_pickle(f'out/build21_{sys.argv[2]}.pkl')
K = pd.read_pickle('out/compo3_w3K1.pkl')
rows = []
for x in sys.argv[3:]:
    D = pd.read_pickle(f'out/build21_d24{x}.pkl')
    A = pd.read_pickle(f'out/build21_a24{x}.pkl')
    for t in T:
        ix = REF[t][0]
        R = REF[t][3]
        k = ix.get_level_values(0).values
        te = k == 'test'
        lb = k == 'L'
        if not lb.any() or t not in D:
            continue
        lab = (
            pd.read_csv(ROOT / f'train/{t}.csv')
            .set_index('row_id')
            .label.reindex(ix.get_level_values(1).values[lb])
            .values
        )
        n = len(k)
        pres = np.maximum(np.asarray(K[t]['pres'], float), 0.02)
        sh = np.asarray(K[t]['n'], float)
        sh = np.maximum(sh, 0.02 * sh.sum())
        sh /= sh.sum()

        def al(O):
            i2, l = O[t][:2]
            l = pd.DataFrame(l, index=i2)
            l = l[~l.index.duplicated()].reindex(ix).values
            return l - np.logaddexp.reduce(l, 1)[:, None]

        Ld, La = al(D), al(A)
        syn = np.log((np.exp((Ld[:, 1:] - Ld[:, :1]).clip(-40, 40)) * pres).sum(1))
        W = La[:, 1:] + np.log(sh)
        for g_ in sorted(set(lab)):
            g = int(g_[1])
            if R[:, g].sum() < 5:
                continue
            pos = np.zeros(n)
            pos[np.where(lb)[0][lab == g_]] = 1
            wr = np.zeros(n)
            wr[te] = R[:, 0]
            wo = np.zeros(n)
            wo[te] = R[:, 1:].sum(1) - R[:, g]
            wo[np.where(lb)[0][lab != g_]] = 1
            rows.append(
                (
                    x,
                    t,
                    g,
                    wauc(syn, pos, wr),
                    wauc(W[:, g - 1] - np.logaddexp.reduce(np.delete(W, g - 1, 1), 1), pos, wo),
                )
            )
D = pd.DataFrame(rows, columns=['run', 't', 'g', 'det', 'att'])
P = D.pivot_table(index=['t', 'g'], columns='run', values=['det', 'att'], sort=False)
print(P.round(4).to_string())
print(
    D.groupby('run', sort=False)[['det', 'att']]
    .mean()
    .round(4)
    .assign(mean=lambda d: (d.det + d.att) / 2)
    .to_string()
)
