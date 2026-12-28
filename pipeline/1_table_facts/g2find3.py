"""Cleaner version of out/g2find.py: which column split did generator 2 use, and are its rows there at all?  For every split of the rule (seeds 50400-50430): glued released rows against the COPIES of the other generators that are present (weights = their known numbers); plain values, five folds; both sides are proper densities, so the log ratio r is bounded and calibrated on held-out copies.
Evidence = sum over the synthetic test rows (weight w = P(synthetic)) of log(1 - e + e exp(r)), e = 30 / S.  Control: the same with held-out copies of the other generators in place of the test rows (must be negative).
python out/g2find3.py TABLE COMPO RUN WORKERS"""

import sys, os

A_ = sys.argv[1:]
sys.argv = ['x']
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import numpy as np, pandas as pd, time, warnings

warnings.filterwarnings('ignore')
from common_i import load
from joblib import Parallel, delayed
from rawnb import parts
import lightgbm as lgb
from sklearn.metrics import roc_auc_score as auc

t, CO, RUN = A_[:3]
W = int(A_[3])
D_ = 'big/rawnn'
NC, NG = int(os.environ.get('NC', 24000)), int(os.environ.get('NG', 10000))
NR = int(os.environ.get('NR', 300))
tr, te, fe, num, cat = load(t)
D = tr[tr.label == 'real'].reset_index(drop=True)
n = len(D)
d = len(fe)
isn = [c in num for c in fe]
ref = D


def split(seed):
    m = np.zeros(d, bool)
    m[np.random.default_rng(seed).choice(d, int(round(0.4 * d)), replace=False)] = True
    return m


z = np.load(f'{D_}/{t}.npz', allow_pickle=True)
y = z['y'].astype(int)
F = z['F'].astype(int)
nT = int(z['nT'])
XT = np.hstack([z['TN'], z['TC'].astype(np.float32)])[:nT]
H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
h_ = pd.DataFrame(np.asarray(H[1]), index=H[0]).loc['test']
h_ = h_[~h_.index.duplicated()].reindex(te.row_id.values).values
K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
c = np.asarray(K['n'], float).copy()
S = float(K['S'])
q_ = h_ + np.log(np.maximum(np.r_[nT - S, c], 1e-3) / nT)
w = 1 - np.exp(q_[:, 0] - np.logaddexp.reduce(q_, 1))
c[1] = 0
c[c < 5] = 0
rs = np.random.RandomState(3)
co = []
cw = []
for g in np.where(c > 0)[0] + 1:
    i = np.where((y == g) & ((F >= 1000) | (F >= 200) & (F < 500)))[0]
    i = i if len(i) > 3000 else np.where(y == g)[0]
    i = rs.permutation(i)[: max(int(NC * c[g - 1] / c.sum()), 1500)]
    co.append(i)
    cw.append(np.full(len(i), c[g - 1] / len(i)))
co, cw = np.concatenate(co), np.concatenate(cw)
XC = np.hstack([z['N'][co], z['C'][co].astype(np.float32)])
fF = np.unique(F[co])
ff = dict(zip(fF, rs.permutation(len(fF)) % 5))
fc = np.array([ff[x] for x in F[co]])
fo = rs.permutation(n) % 5
cw /= cw.sum()


def one(seed, m):
    r = np.random.RandomState(seed)
    G = []
    fg = []
    for k in range(5):
        h = np.where(fo == k)[0]
        a, b = r.choice(h, NG // 5), r.choice(h, NG // 5)
        q = a != b
        X = D[fe].iloc[a[q]].reset_index(drop=True).copy()
        Y = D[fe].iloc[b[q]].reset_index(drop=True)
        G.append(pd.concat([X[[c]] if not m[j] else Y[[c]] for j, c in enumerate(fe)], axis=1))
        fg.append(np.full(q.sum(), k))
    N_, C_ = parts(pd.concat(G, ignore_index=True), fe, isn, num, cat, D)
    XG = np.hstack([N_, C_.astype(np.float32)])
    fg = np.concatenate(fg)
    rt = np.zeros(nT)
    rc = np.zeros(len(co))
    rg = np.zeros(len(XG))
    for k in range(5):
        a, b = fc != k, fg != k
        X = np.vstack([XC[a], XG[b]])
        Y = np.r_[np.zeros(a.sum()), np.ones(b.sum())]
        ww = np.r_[cw[a] / cw[a].sum(), np.full(b.sum(), 1 / b.sum())] * len(Y) / 2
        bs = lgb.train(
            dict(
                objective='binary',
                num_leaves=15,
                learning_rate=0.05,
                min_data_in_leaf=60,
                feature_fraction=0.6,
                bagging_fraction=0.7,
                bagging_freq=1,
                lambda_l2=20,
                verbose=-1,
                num_threads=1,
                seed=k,
            ),
            lgb.Dataset(X, label=Y, weight=ww),
            NR,
        )
        rt += bs.predict(XT, raw_score=True) / 5
        rc[~a] = bs.predict(XC[~a], raw_score=True)
        rg[~b] = bs.predict(XG[~b], raw_score=True)
    from scipy.optimize import minimize_scalar

    sl = minimize_scalar(
        lambda b_: (cw / cw.sum() * np.logaddexp(0, b_ * rc)).sum() + np.logaddexp(0, -b_ * rg).mean(),
        bounds=(0.2, 2.0),
        method='bounded',
    ).x
    e = 30 / S
    f = lambda r, ww: float((ww * np.log(1 - e + e * np.exp(sl * r))).sum())
    sc = [(f(rt, w) if x is None else 0) for x in (None,)][0]
    best = max(
        ((w * np.log(1 - x / S + x / S * np.exp(sl * rt))).sum(), x) for x in (5, 10, 20, 30, 40, 60, 80)
    )
    A = auc(
        np.r_[np.zeros(len(co)), np.ones(len(rg))],
        np.r_[rc, rg],
        sample_weight=np.r_[cw, np.full(len(rg), 1 / len(rg))],
    )
    ctl = f(rc, cw / cw.sum() * S)
    exp_ = (1 - 30 / S) * ctl + 30 * np.log(1 - e + e * np.exp(sl * rg)).mean()
    return seed, m, sc, best, A, sl, ctl, exp_, sl * rt


M = {}
for s in range(50400, 50431):
    m = split(s)
    M.setdefault(m.tobytes(), (s, m))
if os.environ.get('ADDV'):
    V = pd.read_pickle('votes8.pkl')[t]
    v = np.array(V[0][0][0]).astype(bool)
    fs = list(V[1])
    v = np.array([v[fs.index(c)] for c in fe])
    (v.tobytes() in M or (~v).tobytes() in M) or M.setdefault(v.tobytes(), (0, v))
if os.environ.get('CAND'):
    M = {}
    for q in os.environ['CAND'].split('+'):
        for m, z_, s_ in pd.read_pickle(f'out/g2mf_{t}_{q}.pkl')['cand'][: int(os.environ.get('NCA', 20))]:
            m = np.asarray(m, bool)
            (m.tobytes() in M or (~m).tobytes() in M) or M.setdefault(m.tobytes(), (100 + len(M), m))
t0 = time.time()
R = Parallel(W, batch_size=1)(delayed(one)(*v) for v in M.values())
R.sort(key=lambda x: -x[2])
print(t, 'synthetic %.0f' % S, 'others', c.round().astype(int).tolist(), '%.0fs' % (time.time() - t0))
print(
    'evidence n=30 | best (n) | seed | split | AUC glued against copies | slope | control: copies only, copies + 30 glued'
)
for x in R[:6] + R[-1:]:
    print(
        '%+7.2f | %+7.2f (%d) | %d | %s | %.3f | %.2f | %+.1f, %+.1f'
        % (x[2], x[3][0], x[3][1], x[0], ''.join('x' if q else '.' for q in x[1]), x[4], x[5], x[6], x[7]),
        flush=True,
    )
pd.to_pickle([(x[0], x[1], x[2], x[8]) for x in R], f'out/g2find3_{t}.pkl')
