"""Do the labelled rows of a generator deviate more from the simulated fits than one simulated fit deviates from the others?  z of every column bin (shares) for the labelled rows / the expected test rows (weights) and for each simulated fit left out (as many rows): mean z^2 and share of |z| > 3
python out/g3lab.py RUN COMPO G SRC TABLES [lab|test]"""

import sys, os

a = sys.argv[1:]
sys.argv = ['x']
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import warnings

warnings.filterwarnings('ignore')
from common_i import *
from rawnb import setup
from gcheck import rows
import glob, re
from joblib import Parallel, delayed

RUN, CO, g, SR, TB = a[0], a[1], int(a[2]), a[3], a[4]
WH = a[5] if len(a) > 5 else 'lab'
d_, m_ = SR.split(':')


def one(t):
    import warnings

    warnings.filterwarnings('ignore')
    tr, te, D, fe, num, cat, X_, isn, h = setup(t)
    lb = tr[tr.label == f'G{g}']
    R = D[fe]
    nT = len(te)
    if WH == 'lab':
        if not len(lb):
            return None
        S, w = lb[fe], np.ones(len(lb))
    else:
        H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
        K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
        n = np.r_[nT - float(K['S']), np.asarray(K['n'], float)]
        if n[g] < 20:
            return None
        L = pd.DataFrame(np.asarray(H[1], float), index=H[0]).loc['test']
        L = L[~L.index.duplicated()].reindex(te.row_id.values).values
        q = L + np.log(np.maximum(n, 1e-3) / n.sum())
        S, w = te[fe], np.exp(q - np.logaddexp.reduce(q, 1)[:, None])[:, g]
    ne = w.sum() ** 2 / (w**2).sum()
    F = []
    for c in fe:
        if c in cat:
            lv = R[c].astype(str).value_counts(normalize=True)
            lv = lv[lv > 0.02].index[:12]
            F.append(
                lambda S, c=c, lv=lv: np.column_stack([(S[c].astype(str).values == l) for l in lv]).astype(
                    float
                )
            )
        else:
            v = R[c].astype(float).values
            e = np.unique(np.quantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]))
            F.append(
                lambda S, c=c, e=e: np.column_stack(
                    [
                        (S[c].astype(float).values >= e[i])
                        & ((S[c].astype(float).values < e[i + 1]) | (i == len(e) - 2))
                        for i in range(len(e) - 1)
                    ]
                ).astype(float)
            )
    ph = lambda S: np.column_stack([f(S) for f in F])
    Z = []
    for f in sorted(glob.glob(f'{d_}/{t}_f*.pkl')):
        k = int(re.search(r'_f(\d+)', f)[1])
        if 1000 <= k < 1100 or 425 <= k < 500:
            z = rows(t, k, d_)
            if m_ in z and len(z[m_]) >= 300:
                Z.append(ph(z[m_]))
    if len(Z) < 8:
        return None
    P = np.array([z.mean(0) for z in Z])
    x = (w[:, None] * ph(S)).sum(0) / w.sum()
    r0 = ph(R).mean(0)
    rs = np.random.RandomState(0)

    def zz(x, P):
        mu = P.mean(0)
        v = P.var(0, ddof=1) + np.maximum(mu * (1 - mu), 0.004) / ne
        return (x - mu) / np.sqrt(v * (1 + 1 / len(P)))

    A = zz(x, P)
    B = []
    for i, z in enumerate(Z):
        B.append(zz(z[rs.randint(0, len(z), max(int(ne), 10))].mean(0), np.delete(P, i, 0)))
    B = np.array(B)
    return (
        t,
        h,
        ne,
        len(Z),
        (A**2).mean(),
        (B**2).mean(),
        np.quantile((B**2).mean(1), 0.9),
        ((B**2).mean(1) < (A**2).mean()).mean(),
        (np.abs(A) > 3).mean(),
        (np.abs(B) > 3).mean(),
        np.abs(x - r0).mean(),
        np.mean([np.abs(z[rs.randint(0, len(z), max(int(ne), 10))].mean(0) - r0).mean() for z in Z]),
    )


R = pd.DataFrame(
    [x for x in Parallel(6)(delayed(one)(t) for t in (TABLES if TB == 'all' else TB.split(','))) if x],
    columns=[
        't',
        'h',
        'n',
        'fits',
        'z2',
        'z2 one fit',
        'q90',
        'rank',
        '>3',
        '>3 fit',
        '|share-real|',
        'fit |share-real|',
    ],
).sort_values('h')
print(R.round(3).to_string(index=False))
print('mean', R.iloc[:, 4:].mean().round(3).to_dict())
