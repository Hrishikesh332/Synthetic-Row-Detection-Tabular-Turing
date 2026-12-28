"""first against fourth generator on the plain values with a very large number of simulated rows (both generators are cheap): strict hold-out by real rows.  python g14n.py TABLE ROWS_PER_CLASS WORKERS [lgb,mlp]"""

import os

os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
import sys, time
import numpy as np, pandas as pd, warnings

warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score as auc


def setup(t):
    from ordfind import data

    tr, te, feats, num, cat, A, R, X, isn = data(t, 1000)
    D = tr[tr.label == 'real'].reset_index(drop=True)
    return tr, te, D, feats, num, cat, X, isn, len(A)


def codes(D, feats, isn, num, cat, ref):
    """numbers: normal score of the rank among the reference values, categories: one-hot of the levels of the reference"""
    from scipy.stats import norm

    o = []
    nm = []
    for j, c in enumerate(feats):
        if isn[j]:
            v = np.sort(ref[c].values.astype(float))
            x = D[c].values.astype(float)
            u = (np.searchsorted(v, x, 'left') + np.searchsorted(v, x, 'right')) / 2 / len(v)
            o.append(norm.ppf(u.clip(0.3 / len(v), 1 - 0.3 / len(v)))[:, None])
            nm.append(c)
        else:
            lv = ref[c].astype(str).value_counts().index[:40]
            x = D[c].astype(str).values
            o.append((x[:, None] == np.array(lv, dtype=object)[None]).astype(float))
            nm += [f'{c}={l}' for l in lv]
    return np.hstack(o).astype(np.float32)


def gen(t, seed, m, B, num, cat, feats, hs, G, leafs=(20, 30)):
    """m rows of each generator from a random fit set of hs of the rows B"""
    from g1pert import pert
    from seqs import seq
    from tabturing.copies.grids import round_to_grid

    if os.environ.get('G14NEW') == '1':
        import newg

        rs = np.random.RandomState(seed)
        A = B.iloc[rs.permutation(len(B))[:hs]].reset_index(drop=True)[feats]
        return [
            round_to_grid(s[feats], num, cat, G)[feats]
            for s in (newg.g1(A, num, cat, m, rs), newg.g4(A, num, cat, m, rs, newg.w4(t), min(leafs)))
        ]
    rs = np.random.RandomState(seed)
    A = B.iloc[rs.permutation(len(B))[:hs]].reset_index(drop=True)
    S1 = pert(A[feats], num, cat, m, rs, w=float(rs.uniform(0.045, 0.05)), shape='g', eps=0.2)
    S4 = seq(A[feats], num, cat, m, rs, order='rand', leaf=int(rs.choice(leafs)), enc='onehot')
    return [round_to_grid(s[feats], num, cat, G)[feats] for s in (S1, S4)]


def many(t, M, B, num, cat, feats, hs, isn, ref, W, seed0, m=500, leafs=(20, 30)):
    from tabturing.copies.grids import table_grids

    G = table_grids(t)

    def job(s):
        a, b = gen(t, s, m, B, num, cat, feats, hs, G, leafs)
        return codes(a, feats, isn, num, cat, ref), codes(b, feats, isn, num, cat, ref)

    O = Parallel(W)(delayed(job)(seed0 + i) for i in range(int(np.ceil(M / m))))
    return np.concatenate([a for a, _ in O]), np.concatenate([b for _, b in O])


def mlp(X, y, XE, yE, steps, hid=512, ens=1, bs=1024, lr=2e-3, dev='cpu', drop=0.1, log=None, wd=1e-2):
    import torch, torch.nn as nn

    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    T = torch.tensor((X - mu) / sd)
    Y = torch.tensor(y.astype(np.float32))
    E = torch.tensor((XE - mu) / sd).to(dev)
    net = nn.Sequential(
        nn.Linear(X.shape[1], hid),
        nn.SiLU(),
        nn.Dropout(drop),
        nn.Linear(hid, hid),
        nn.SiLU(),
        nn.Dropout(drop),
        nn.Linear(hid, hid),
        nn.SiLU(),
        nn.Linear(hid, 1),
    ).to(dev)
    op = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(op, lr, total_steps=steps, pct_start=0.1)
    n = len(T)
    pm = torch.randperm(n)
    p = 0
    for s in range(steps):
        if p + bs > n:
            pm = torch.randperm(n)
            p = 0
        i = pm[p : p + bs]
        p += bs
        l = nn.functional.binary_cross_entropy_with_logits(net(T[i].to(dev))[:, 0], Y[i].to(dev))
        op.zero_grad()
        l.backward()
        op.step()
        sch.step()
        if log and (s + 1) % log == 0:
            net.eval()
            print('   step', s + 1, 'AUC %.4f' % auc(yE, net(E)[:, 0].detach().cpu().numpy()), flush=True)
            net.train()
    net.eval()
    with torch.no_grad():
        return net(E)[:, 0].cpu().numpy(), (net, mu, sd)


if __name__ == '__main__':
    t, M, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ms = (sys.argv[4] if len(sys.argv) > 4 else 'lgb').split(',')
    t0 = time.time()
    tr, te, D, feats, num, cat, X_, isn, h = setup(t)
    D = D.iloc[np.random.RandomState(5).permutation(len(D))].reset_index(drop=True)
    nU = int(0.6 * len(D))
    U, V = D.iloc[:nU], D.iloc[nU:]
    hs = min(h, nU // 2 + nU // 4)
    E1, E4 = many(t, 4000, V, num, cat, feats, min(h, len(V)), isn, U, W, 900000)
    XE = np.vstack([E1, E4])
    yE = np.r_[np.ones(len(E1)), np.zeros(len(E4))]
    a, b = many(t, M, U, num, cat, feats, hs, isn, U, W, 1)
    print(
        t, 'rows U', nU, 'V', len(V), 'fit set', hs, 'features', a.shape, f'{time.time()-t0:.0f}s', flush=True
    )
    for m in [v for v in (6400, 25600, 102400, 409600) if v <= M]:
        X = np.vstack([a[:m], b[:m]])
        y = np.r_[np.ones(m), np.zeros(m)]
        if 'lgb' in ms:
            import lightgbm as lgb

            for lv, nr in ((15, 400), (63, 600)):
                q = lgb.train(
                    dict(
                        objective='binary',
                        num_leaves=lv,
                        learning_rate=0.05,
                        feature_fraction=0.5,
                        bagging_fraction=0.6,
                        bagging_freq=1,
                        min_data_in_leaf=60,
                        lambda_l2=20.0,
                        verbose=-1,
                        num_threads=4,
                        max_bin=255,
                    ),
                    lgb.Dataset(X, label=y),
                    nr,
                )
                print(
                    t,
                    'rows per class',
                    m,
                    'trees',
                    lv,
                    nr,
                    'AUC %.4f' % auc(yE, q.predict(XE)),
                    f'{time.time()-t0:.0f}s',
                    flush=True,
                )
        if 'mlp' in ms:
            import torch

            torch.set_num_threads(4)
            z, _ = mlp(X, y, XE, yE, int(min(6000, max(1500, m * 2 / 1024 * 12))))
            print(
                t, 'rows per class', m, 'network AUC %.4f' % auc(yE, z), f'{time.time()-t0:.0f}s', flush=True
            )
