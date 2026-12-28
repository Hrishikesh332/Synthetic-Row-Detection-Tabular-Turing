"""Every generator was fitted once per table, so all its rows share the peculiarities of this one fit (generator 8: whole columns are shifted by up to 1.7 standard deviations); the copies come from many fits and show only the average.
One step of an EM with a tilted component:  p_g(x) of the test = p_g(x) of the copies * exp(r_g(x)); r_g is learned from the test rows themselves: rows weighted with the present posterior of g against copies of g, plain values only, five folds over the rows (a row is never scored by a model that has seen it).  No labels are used here; the labelled rows are the check.
python tilt.py TABLES RUN COMPO GENS WORKERS OUT     -> out/tilt/{OUT}_{t}.pkl : r (test rows, then labelled rows) per generator, and the values for held-out copies (normaliser)     env NR rounds (120), LVS leaves (6), NS copies (12000)"""

import sys, os

a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
import numpy as np, pandas as pd, lightgbm as lgb
from common_i import load
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score as auc

RUN, CO = a[1:3]
GEN = [int(x) for x in a[3].split(',')]
NR, LVS, NS = int(os.environ.get('NR', 120)), int(os.environ.get('LVS', 6)), int(os.environ.get('NS', 12000))
D = 'big/rawnn'
MINN = float(os.environ.get('MINN', 20))
os.makedirs('out/tilt', exist_ok=True)


def post(t):
    """posterior over real and nine generators with the final detection and attribution"""
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
    P = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
    ix, L = P[0], np.asarray(P[1], float)
    te = load(t)[1]
    n = np.r_[len(te) - float(K['S']), np.asarray(K['n'], float)]
    L = L[~ix.duplicated()]
    ix = ix[~ix.duplicated()]
    return ix, L, n


def balance(L, n, it=60):
    """posterior with class offsets so that the weights of every class add up to its known count (env BAL=1)"""
    lp = np.log(np.maximum(n, 1e-3) / n.sum())
    o = np.zeros(len(n))
    k = n > 5
    for _ in range(it):
        q = L + lp + o
        q = np.exp(q - np.logaddexp.reduce(q, 1)[:, None])
        s = q.sum(0)
        d = np.where(k, np.log(np.maximum(n, 1e-9) / np.maximum(s, 1e-9)), 0.0).clip(-1, 1)
        o += d - d[0]
        if np.abs(d[k]).max() < 1e-3:
            break
    return q, o


def one(t):
    ix, L, n = post(t)
    z = np.load(f'{D}/{t}.npz', allow_pickle=True)
    y = z['y'].astype(int)
    F = z['F'].astype(int)
    nT = int(z['nT'])
    T_ = np.hstack([z['TN'], z['TC'].astype(np.float32)])
    rid = z['rid']
    key = pd.MultiIndex.from_arrays([['test'] * nT + ['L'] * (len(rid) - nT), rid])
    q = ix.get_indexer(key)
    assert (q >= 0).all()
    L = L[q]
    Q = L + np.log(np.maximum(n, 1e-3) / n.sum())
    Q = np.exp(Q - np.logaddexp.reduce(Q, 1)[:, None])
    Q = np.vstack([balance(L[:nT], n)[0], Q[nT:]]) if int(os.environ.get('BAL', '0')) else Q
    rs = np.random.RandomState(1 + int(os.environ.get('TSEED', '0')))
    fT = rs.randint(0, 5, nT)
    o = {}
    N_, C_ = z['N'], z['C']
    for g in GEN:
        if n[g] < MINN:
            continue
        w0 = Q[:nT, g]
        c = np.where((y == g) & ((F >= 1000) & (F < 1700) | (F >= 200) & (F < 500)))[0]
        c = np.where(y == g)[0] if len(c) < 2000 else c
        c = np.sort(rs.permutation(c)[:NS])
        fF = np.unique(F[c])
        ff = dict(zip(fF, rs.permutation(len(fF)) % 5))
        fc = np.array([ff[x] for x in F[c]]) if len(fF) >= 5 else rs.randint(0, 5, len(c))
        X0 = np.hstack([N_[c], C_[c].astype(np.float32)])
        u = w0 > 0.02
        r = np.zeros(len(T_))
        r0 = np.zeros(len(c))
        for f in range(5):
            tr = fc != f
            ut = u & (fT != f)
            X = np.vstack([X0[tr], T_[:nT][ut]])
            Y = np.r_[np.zeros(tr.sum()), np.ones(ut.sum())]
            W = np.r_[np.ones(tr.sum()), w0[ut] * tr.sum() / w0[ut].sum()]
            m = lgb.train(
                dict(
                    objective='binary',
                    learning_rate=0.05,
                    num_leaves=LVS,
                    min_data_in_leaf=20,
                    min_sum_hessian_in_leaf=float(os.environ.get('MSH', 1.0)),
                    feature_fraction=0.5,
                    bagging_fraction=0.7,
                    bagging_freq=1,
                    lambda_l2=30,
                    num_threads=1,
                    verbose=-1,
                    seed=f + 100 * int(os.environ.get('TSEED', '0')),
                ),
                lgb.Dataset(X, label=Y, weight=W),
                NR,
            )
            p = m.predict(T_, raw_score=True)
            r[:nT][fT == f] = p[:nT][fT == f]
            r[nT:] += p[nT:] / 5
            r0[fc == f] = m.predict(X0[fc == f], raw_score=True)
        A = auc(
            np.r_[np.zeros(len(c)), np.ones(u.sum())],
            np.r_[r0, r[:nT][u]],
            sample_weight=np.r_[np.ones(len(c)), w0[u]],
        )
        o[g] = dict(r=r, r0=r0, auc=A)
    pd.to_pickle(dict(key=key, nT=nT, o=o), f'out/tilt/{a[5]}_{t}.pkl')
    return t, {g: (round(n[g]), round(v['auc'], 3)) for g, v in o.items()}


if __name__ == '__main__':
    for t, s in Parallel(int(a[4]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in a[0].split(',')
    ):
        print(t, ' '.join(f'G{g} n {v[0]} AUC {v[1]:.3f} |' for g, v in s.items()), flush=True)
