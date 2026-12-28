"""mean z^2 of the posterior-weighted marginals per table and class (out/mixfit.py) for a finished run: python out/mixall.py RUN COMPO     -> table, out/mixall_{RUN}.pkl"""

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

RUN, CO = (a + ['', ''])[:2]


def marg(t):
    """basis functions, mean and between-fit variance of the shares per class (0 real, 1..9)"""
    import warnings

    warnings.filterwarnings('ignore')
    tr, te, D, fe, num, cat, X_, isn, h = setup(t)
    GA = pd.read_pickle('out/g6a_share.pkl')
    R = D[fe]
    F = []
    nm = []
    co = []
    for c in fe:
        if c in cat:
            lv = R[c].astype(str).value_counts(normalize=True)
            lv = lv[lv > 0.02].index[:12]
            F.append(
                lambda S, c=c, lv=lv: np.column_stack([(S[c].astype(str).values == l) for l in lv]).astype(
                    float
                )
            )
            nm += [f'{c}={l}' for l in lv]
            co += [c] * len(lv)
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
            nm += [f'{c}:q{i}' for i in range(len(e) - 1)]
            co += [c] * (len(e) - 1)
    ph = lambda S: np.column_stack([f(S) for f in F])
    r = ph(R)
    M = [r.mean(0)]
    V = [r.mean(0) * (1 - r.mean(0)) / len(r)]
    for g in range(1, 10):
        Z = []
        for f in sorted(glob.glob(f'rows_tp/{t}_f*.pkl')):
            k = int(re.search(r'_f(\d+)', f)[1])
            if 1000 <= k < 1100 or 425 <= k < 500:
                z = rows(t, k, 'rows_tp')
                m = {1: 'G1a', 6: 'G6a'}.get(g, f'G{g}')
                if m in z and len(z[m]) >= 300:
                    x = ph(z[m]).mean(0)
                    x = (
                        x * GA.get(t, 0.5) + (1 - GA.get(t, 0.5)) * ph(z['G6c']).mean(0)
                        if g == 6 and 'G6c' in z
                        else x
                    )
                    Z.append(x)
        Z = np.array(Z) if len(Z) > 4 else np.tile(M[0], (5, 1))
        M.append(Z.mean(0))
        V.append(Z.var(0, ddof=1))
    return dict(T=ph(te), M=np.array(M), V=np.array(V), nm=nm, co=np.array(co), te=te.row_id.values, h=h)


def zst(B, W, n):
    o = np.full(10, np.nan)
    for g in range(10):
        if n[g] < 15:
            continue
        w = W[:, g]
        ne = w.sum() ** 2 / (w**2).sum()
        x = (w[:, None] * B['T']).sum(0) / w.sum()
        z = (x - B['M'][g]) / np.sqrt(B['V'][g] + np.maximum(B['M'][g] * (1 - B['M'][g]), 0.004) / ne)
        o[g] = (z**2).mean()
    return o


if __name__ == '__main__':
    H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')
    BB = dict(zip(TABLES, Parallel(9)(delayed(marg)(t) for t in TABLES)))
    pd.to_pickle(BB, 'out/marg.pkl')
    o = []
    for t in TABLES:
        B = BB[t]
        nT = len(B['te'])
        n = np.r_[nT - float(K[t]['S']), np.asarray(K[t]['n'], float)]
        L = pd.DataFrame(np.asarray(H[t][1], float), index=H[t][0]).loc['test']
        L = L[~L.index.duplicated()].reindex(B['te']).values
        q = L + np.log(np.maximum(n, 1e-3) / n.sum())
        W = np.exp(q - np.logaddexp.reduce(q, 1)[:, None])
        o.append(np.r_[zst(B, W, n), W.sum(0) - n])
    R = pd.DataFrame(
        o, index=TABLES, columns=['real'] + [f'G{g}' for g in range(1, 10)] + [f'd{g}' for g in range(10)]
    )
    pd.to_pickle(R, f'out/mixall_{RUN}.pkl')
    print(R.iloc[:, :10].round(1).to_string())
    print('mean', R.iloc[:, :10].mean().round(2).to_dict())
    print('sum of weights minus count, tables with a difference above 8')
    d = R.iloc[:, 10:]
    print(d[(d.abs() > 8).any(axis=1)].round(0).to_string())
