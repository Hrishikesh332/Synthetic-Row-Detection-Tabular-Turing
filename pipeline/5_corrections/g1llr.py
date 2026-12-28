"""Correction for generator 1: my copies were made with rank noise of sd .045-.05, the test rows and the labelled rows say about .036 (out/g4ev.py, sets g1w, g1s, g1e).  log p(x | right noise) / p(x | old copies) for every test row and labelled row: trees over paired simulations (same hidden rows, old and new noise) on plain values, linked pairs and the kernel density of the real rows that are not in the hidden set, folds over the fits.
python out/g1llr.py TABLES FITS WORKERS TAG    -> out/g4llr/{TAG}_{t}.pkl     env E1 = redraw probabilities of the new copies (.2,.25)"""

import sys, os

A2 = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, 'out')
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings

warnings.filterwarnings('ignore')
import lightgbm as lgb
from common_i import load
from joblib import Parallel, delayed
from g4code import setup
from g1pert import pert

E1 = [float(x) for x in os.environ.get('E1', '.18,.27').split(',')]
WG = [float(x) for x in os.environ.get('WG', '.032,.04').split(',')]


def sel(R, num, cat):
    """which pairs of columns are linked (from all real rows)"""
    n = len(R)
    Rc = {c: R[c].astype(str) for c in cat}
    sh = {c: Rc[c].value_counts(normalize=True) for c in cat}
    prs = []
    for i, a in enumerate(cat):
        for b in cat[i + 1 :]:
            j = (Rc[a] + '|' + Rc[b]).value_counts() / n
            mi = sum(p * np.log(p / (sh[a][k.split('|')[0]] * sh[b][k.split('|')[1]])) for k, p in j.items())
            prs.append((mi, a, b))
    prs = sorted(prs, key=lambda x: -x[0])[:25]
    nc = []
    for a in num:
        rk = pd.Series(R[a].values.astype(float)).rank().values / n
        for b in cat:
            g = pd.Series(rk).groupby(Rc[b].values)
            m = g.mean()
            w = sh[b].reindex(m.index)
            nc.append((float((w * (m - 0.5) ** 2).sum() * 12), a, b))
    nc = [x for x in sorted(nc, key=lambda x: -x[0])[:20] if x[0] > 0.05]
    rr = (
        np.corrcoef(np.column_stack([pd.Series(R[a].values.astype(float)).rank().values for a in num]).T)
        if len(num) > 1
        else np.ones((1, 1))
    )
    nn = sorted(
        [(-abs(rr[i, j]), i, j, float(np.sign(rr[i, j]))) for i in range(len(num)) for j in range(i)]
    )[:25]
    return prs, nc, nn


def feat(S, R, num, cat, SL):
    """features of the rows S with the statistics of the reference R"""
    prs, nc, nn = SL
    n = len(R)
    Rc = {c: R[c].astype(str) for c in cat}
    Sc = {c: S[c].astype(str) for c in cat}
    sh = {c: Rc[c].value_counts(normalize=True) for c in cat}
    srt = {a: np.sort(R[a].values.astype(float)) for a in num}
    rk = lambda a, x: (np.searchsorted(srt[a], x, 'left') + np.searchsorted(srt[a], x, 'right')) / 2 / n
    U = {a: rk(a, S[a].values.astype(float)) for a in num}
    UR = {a: rk(a, R[a].values.astype(float)) for a in num}
    o = [U[a] for a in num] + [Sc[c].map(sh[c]).fillna(0).values for c in cat]
    tot = np.zeros(len(S))
    unk = np.zeros(len(S))
    for mi, a, b in prs:
        j = (Rc[a] + '|' + Rc[b]).value_counts() / n
        p = (Sc[a] + '|' + Sc[b]).map(j).fillna(0).values
        l = np.log(
            (p * n + 0.3)
            / n
            / (Sc[a].map(sh[a]).fillna(1 / n).values * Sc[b].map(sh[b]).fillna(1 / n).values)
        )
        o.append(l)
        tot += np.minimum(l, 0)
        unk += p == 0
    for e, a, b in nc:
        x = S[a].values.astype(float)
        k = Sc[b].values
        q = np.full(len(S), -1.0)
        for lv, v in R[a].groupby(Rc[b].values):
            i = np.where(k == lv)[0]
            v = np.sort(v.values.astype(float))
            q[i] = (np.searchsorted(v, x[i], 'left') + np.searchsorted(v, x[i], 'right')) / 2 / len(v)
        o.append(q)
    for c_, i, j, s in nn:
        o.append(U[num[i]] - s * U[num[j]] - (0 if s > 0 else 1))
    A = np.column_stack([U[a] for a in num]).astype(np.float32)
    B = np.column_stack([UR[a] for a in num]).astype(np.float32)
    D = np.zeros((len(S), n), np.float32)
    D += (A**2).sum(1)[:, None]
    D += (B**2).sum(1)[None]
    D -= 2 * A @ B.T
    D = np.maximum(D, 0)
    C = np.zeros((len(S), n), np.float32)
    for c in cat:
        g = Sc[c].map(sh[c]).fillna(0.5 / n).values.astype(np.float32) * 0.2
        m = Sc[c].values[:, None] == Rc[c].values[None]
        C += np.where(m, np.log(0.8 + g)[:, None], np.log(g)[:, None])
    kd = []
    for w in (0.025, 0.036, 0.05):
        E = C - D / (2 * w * w)
        mx = E.max(1)
        kd.append(mx + np.log(np.exp(E - mx[:, None]).mean(1)) - len(num) * np.log(w))
    return np.column_stack(o + [tot, unk, kd[1], kd[0] - kd[1], kd[2] - kd[1]]).astype(np.float32)


def one(t, K):
    from tabturing.copies.grids import table_grids, round_to_grid

    tr, R, num, cat, h = setup(t)
    te = load(t)[1]
    lb = tr[tr.label != 'real']
    G = table_grids(t)
    SL = sel(R, num, cat)
    fe = [c for c in tr.columns if c in num + cat]
    F = []
    Y = []
    Z = []
    hh = min(h, len(R) * 3 // 5)
    T_ = pd.concat([te[fe], lb[fe]], ignore_index=True)
    for s in range(K):
        rs = np.random.RandomState(4000 + s)
        p = rs.permutation(len(R))
        A = R[fe].iloc[p[:hh]].reset_index(drop=True)
        B = R[fe].iloc[p[hh:]].reset_index(drop=True)
        B = B if len(B) < 3000 else B.iloc[:3000]
        u = rs.rand() < 0.4
        a = pert(
            A,
            num,
            cat,
            900,
            rs,
            w=float(rs.choice([0.045, 0.045, 0.05])),
            shape='g',
            eps=float(rs.choice([0.17, 0.2, 0.2, 0.23])),
        )
        b = pert(
            A,
            num,
            cat,
            900,
            rs,
            w=float(rs.uniform(*WG) * (3**0.5 if u else 1)),
            shape='u' if u else 'g',
            eps=float(rs.uniform(*E1)),
        )
        for i, x in enumerate((a, b)):
            x = round_to_grid(x[fe], num, cat, G)[fe]
            F.append(feat(x, B, num, cat, SL))
            Y.append(np.full(len(x), i))
            Z.append(np.full(len(x), s))
    XT = []
    for s in range(6):
        rs = np.random.RandomState(9000 + s)
        B = R[fe].iloc[rs.permutation(len(R))[hh:]].reset_index(drop=True)
        XT.append(feat(T_, B.iloc[:3000], num, cat, SL))
    F = np.vstack(F)
    Y = np.concatenate(Y)
    Z = np.concatenate(Z)
    r = np.zeros(len(T_))
    q = np.zeros(len(F))
    for k in range(5):
        a = Z % 5 != k
        b = lgb.train(
            dict(
                objective='binary',
                num_leaves=12,
                learning_rate=0.04,
                min_data_in_leaf=150,
                feature_fraction=0.4,
                bagging_fraction=0.6,
                bagging_freq=1,
                lambda_l2=30,
                verbose=-1,
                num_threads=1,
                seed=k,
            ),
            lgb.Dataset(F[a], label=Y[a]),
            220,
        )
        q[~a] = b.predict(F[~a], raw_score=True)
        for x in XT:
            r += b.predict(x, raw_score=True) / 5 / len(XT)
    from sklearn.metrics import roc_auc_score as auc

    n = len(te)
    os.makedirs('out/g4llr', exist_ok=True)
    pd.to_pickle(
        dict(
            names=['old', 'new'],
            test=te.row_id.values,
            A=np.c_[np.zeros(n), r[:n]],
            lab=lb.row_id.values,
            label=lb.label.values,
            AL=np.c_[np.zeros(len(lb)), r[n:]],
            q=q,
            Y=Y,
        ),
        f'out/g4llr/{A2[3]}_{t}.pkl',
    )
    lab = lb.label.values == 'G1'
    return (
        t,
        auc(Y, q),
        q[Y == 0].mean(),
        q[Y == 1].mean(),
        (r[n:][lab].sum() if lab.any() else np.nan),
        np.log(np.mean(np.exp(q[Y == 0]))),
    )


if __name__ == '__main__':
    for x in Parallel(int(A2[2]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t, int(A2[1])) for t in A2[0].split(',')
    ):
        print(
            '%s AUC old/new %.3f  mean LR old %+.3f new %+.3f  labelled G1 sum %+.1f  normaliser %+.3f' % x,
            flush=True,
        )
