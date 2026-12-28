"""strict check of the networks with the group features (cv/{tag}_{t}.pkl, fits f620-f622, corrected copies only: G2-G8) next to the plain-value models (out/rawnn_ho_{t}ho*.npz, out/rawlgb_ho_{t}ho.npz), row by row, and what a blend gives:   python out/strictmain.py TABLE TAGS RAWTAGS"""

import sys

sys.path.insert(0, '.')
from common_i import *
from fit import CL
from sklearn.metrics import roc_auc_score as auc
from scipy.optimize import minimize

t = sys.argv[1]
D_ = 'big/rawnn'
z = np.load(f'{D_}/{t}ho.npz')
F, y = z['F'], z['y'].astype(int)
ev = np.isin(F, z['ev'])
F, y = F[ev], y[ev]
EV = [620, 621, 622]
G = [2, 3, 4, 5, 6, 7, 8, 9]
nm = lambda a: a - np.logaddexp.reduce(a, 1)[:, None]


def raw(f):
    z = np.load(f)
    L = z['L']
    assert len(L) == len(y) and (z['y'] + 1 == y).all()
    return L


def order():
    o = {}
    for k in EV:
        w = np.where(F == k)[0]
        w = w[y[w] > 1]
        w = [i for i in w if not (y[i] == 4 and False)]
        o[k] = np.array(w)
    return o


O = order()
B = {}


def match(k, m):
    """position in the feature files (fx_ho) of every row of the parquet file, by the number columns; -1 = not found"""
    global _Z
    if '_Z' not in globals():
        _Z = {}
    if k not in _Z:
        z_ = np.load(f'fx_ho/{t}_f{k}.npz', allow_pickle=True)
        _Z[k] = (z_['src'].astype(str), z_['X16'].astype(np.float32), z_['cols'].astype(str)[~z_['big']])
    s, X_, nb = _Z[k]
    S = pd.read_parquet(f'rows_ho/{m}_{t}_f{k}.parquet')
    num = [c for c in load(t)[3] if c in nb]
    cats = [c for c in load(t)[4]]
    a = X_[s == m][:, [list(nb).index(c) for c in num]]
    b = np.column_stack([S[c].values.astype(np.float16).astype(np.float32) for c in num])
    h = lambda v: pd.util.hash_pandas_object(pd.DataFrame(v), index=False).values
    ha, hb = h(a), h(b)
    d = {}
    for i, x in enumerate(ha):
        d.setdefault(x, []).append(i)
    return np.array([d[x].pop(0) if d.get(x) else -1 for x in hb])


def main(tag):
    d = pd.read_pickle(f'cv/{tag}_{t}.pkl')
    o = {}
    for k in EV:
        s, b, p = d[f'f{k}'][:3]
        s = np.asarray(s).astype(str)
        P = np.log(np.asarray(p, float).clip(1e-6))
        Q = np.column_stack(
            [
                (
                    np.logaddexp(P[:, CL.index('G6')], P[:, CL.index('G6b')])
                    if g == 6
                    else P[:, CL.index(f'G{g}')]
                )
                for g in G
            ]
        )
        o[k] = {m: Q[s == m] for m in np.unique(s) if m[0] == 'G'}
    return o


R = {x: raw(f"out/rawnn_ho_{t}ho{x if x!='-' else ''}.npz")[:, 1:] for x in sys.argv[3].split(',')}
R['trees'] = raw(f'out/rawlgb_ho_{t}ho.npz')[:, 1:]
M = {x: main(x) for x in sys.argv[2].split(',')}
MECH = ['G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8']
X = {k: [] for k in [*R, *M]}
Y = []
K = []
for k in EV:
    w = O[k]
    p = 0
    yy = y[w]
    for m in MECH:
        g = int(m[1])
        c = w[yy == g]
        c = c[:800] if m != 'G6c' else c[800:1600]
        if not len(c):
            continue
        q = match(k, m)
        u = q >= 0
        c = c[u]
        Y.append(np.full(len(c), g))
        K.append(np.full(len(c), k))
        for x in R:
            X[x].append(R[x][c])
        for x in M:
            X[x].append(M[x][k][m][q[u]])
Y, K = np.concatenate(Y), np.concatenate(K)
SK_ = [int(v) for v in __import__('os').environ.get('SKIP', '').split(',') if v]
q_ = ~np.isin(Y, SK_)
X = {k: np.vstack(v).astype(float)[q_] for k, v in X.items()}
Y, K = Y[q_], K[q_]
X = {k: nm(np.where(np.isin(np.arange(2, 10), SK_)[None], -30.0, v)) for k, v in X.items()}
yi = Y - 2
w = (1 / np.bincount(yi, minlength=8).clip(1))[yi]
w /= w.sum()
on = [g for g in G if (Y == g).any()]
from scipy.stats import spearmanr

print(
    'row match (rank correlation of log odds G5-G7 inside G5 rows, network against plain values):',
    round(
        spearmanr(
            X[list(M)[0]][Y == 5][:, 3] - X[list(M)[0]][Y == 5][:, 5],
            X[list(R)[0]][Y == 5][:, 3] - X[list(R)[0]][Y == 5][:, 5],
        )[0],
        3,
    ),
)
ll = lambda L: -(w * nm(L)[np.arange(len(yi)), yi]).sum()


def row(n, L):
    L = nm(L)
    print(
        f'{n:28s}',
        'logl %.4f' % ll(L),
        ' '.join(
            f"G{g} {auc(Y==g,L[:,g-2]-np.logaddexp.reduce(np.delete(L,g-2,1),1),sample_weight=w):.4f}"
            for g in on
        ),
        'mean %.4f'
        % np.mean(
            [
                auc(Y == g, L[:, g - 2] - np.logaddexp.reduce(np.delete(L, g - 2, 1), 1), sample_weight=w)
                for g in on
            ]
        ),
    )


for k in X:
    row(k, X[k])


def blend(ks):
    S = np.stack([X[k] for k in ks])
    o = np.zeros_like(S[0])
    P = []
    for k in EV:
        a = K != k
        f = lambda v: -(w[a] * nm(np.tensordot(v, S[:, a], 1))[np.arange(a.sum()), yi[a]]).sum()
        v = minimize(f, np.full(len(ks), 1 / len(ks)), method='Nelder-Mead', options=dict(maxiter=300)).x
        P.append(v)
        o[~a] = nm(np.tensordot(v, S[:, ~a], 1))
    row('+'.join(ks), o)
    print('      weights', np.mean(P, 0).round(2))


import itertools

for c in [q for q in sys.argv[4].split(';') if q] if len(sys.argv) > 4 else []:
    blend(c.split('+'))
if len(sys.argv) > 5:
    X['main'] = nm(np.mean([X[k] for k in M], 0))
    row('mean of all networks', X['main'])
    for c in sys.argv[5].split(';'):
        blend(c.split('+'))
