"""Detection trees: real against the mixture of the present generators (every present generator the same weight), real examples = released rows and held-out likely-real test rows; four folds over the test rows, a test row is scored only by models that have not seen it.  Few rounds: longer training only fits the few real rows (out/hondet.py: real rows no model has seen).
python dtree.py TABLES THREADS COMPO      -> out/dtr/{t}.pkl (rid, D = log odds synthetic : real)       env NS synthetic rows per generator and fit (350), PLANS plan files with the fits and groups"""

import os, sys, json, glob, time, re

T, TH, CO = sys.argv[1].split(','), int(sys.argv[2]), sys.argv[3]


def plan(t):
    for f in ['plan_x9.json', f'plan_e9_{t}.json', f'plan_e9s_{t}.json', f'plan_g9_{t}.json']:
        if os.path.exists(f):
            for n, c in json.load(open(f)):
                if n.split()[-1] == t:
                    return c
    raise SystemExit(f'no plan {t}')


if len(T) > 1:
    for t in T:
        os.system(f'{sys.executable} -W ignore dtree.py {t} {TH} {CO}')
    sys.exit()
t = T[0]
if os.path.exists(f'out/dtr/{t}.pkl'):
    sys.exit()
c = plan(t)
q = re.findall(r'"([^"]*)"', c)
TR_, EV_ = q[1], q[2]
GR = c.split('"')[-1].split()[0].split(',')
for a in ('SUPX', 'SKIPG'):
    m = re.search(rf'\b{a}=(\S+)', c)
    os.environ.update({a: m.group(1)} if m else {})
os.environ.update(DROPH='0', ALLP='0', SEMH='.4', DEV='cpu')
os.environ.setdefault('HPR', 'out/preal_v27d2.pkl')
sys.argv = ['x']
from fin3 import *
from semi import held
import lightgbm as lgb

t0 = time.time()
NS = int(os.environ.get('NS', 350))
M, y, w, FO, EX, ES, FX_, N0 = rows_(t, spec(TR_), spec(EV_), GR, ['t'], 4, 0)
pr = np.asarray(pd.read_pickle(f'out/compo3_{CO}.pkl')[t]['pres'], float)
g = np.array([0 if x == 'real' else int(x[1]) for x in CL])[y]
use = [i for i in range(1, 10) if pr[i - 1] > 0.1 and (g == i).any()]
rs = np.random.RandomState(int(t[1:]))
nf = len(spec(TR_))
idx = [np.where(g == 0)[0]]
for i in use:
    z = np.where(g == i)[0]
    idx.append(np.sort(rs.permutation(z)[: NS * nf * (2 if i == 6 else 1)]))
idx = np.sort(np.concatenate(idx))
X = np.asarray(M[idx], dtype=np.float32)
g = g[idx]
FO = np.asarray(FO)[idx]
W = np.zeros(len(g))
W[g == 0] = 1 / (g == 0).sum()
for i in use:
    W[g == i] = pr[i - 1] / (g == i).sum() / sum(pr[j - 1] for j in use)
W /= W.mean()
print(
    t,
    X.shape,
    'real',
    int((g == 0).sum()),
    'of them held test rows',
    int((FO >= 0).sum()),
    'generators',
    use,
    f'load {time.time()-t0:.0f}s',
    flush=True,
)
PAR = dict(
    objective='binary',
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=30,
    feature_fraction=0.3,
    bagging_fraction=0.6,
    bagging_freq=1,
    lambda_l2=50.0,
    max_bin=63,
    num_threads=TH,
    verbose=-1,
    feature_pre_filter=False,
)
SET = [(200, {}), (350, dict(extra_trees=True)), (350, dict(num_leaves=8, min_data_in_leaf=100))]
keep = [k for k, (sf, kk, s, b) in enumerate(ES)]
S0 = np.asarray(ES[0][2]).astype(str)
te_ = S0 == 'test'
la = S0 == 'L'
D = np.zeros((len(S0), len(SET)))
fT = np.asarray(FX_[0])
assert te_.sum() == len(load(t)[1])
for f in range(4):
    a = FO != f
    d = lgb.Dataset(
        X[a],
        label=(g[a] > 0) * 1.0,
        weight=W[a],
        params=dict(max_bin=63, verbose=-1, feature_pre_filter=False, num_threads=TH),
        free_raw_data=False,
    ).construct()
    for j, (n, p) in enumerate(SET):
        m = lgb.train(dict(PAR, seed=7 + f, **p), d, num_boost_round=n)
        z = np.mean([m.predict(E, raw_score=True) for E in EX], 0)
        q_ = te_ & (fT == f)
        D[q_, j] = z[q_]
        D[la, j] += z[la] / 4
    del d
tr, te = load(t)[:2]
lr = tr[tr.label != 'real']
os.makedirs('out/dtr', exist_ok=True)
o = np.r_[np.where(te_)[0], np.where(la)[0]]
assert la.sum() == len(lr)
pd.to_pickle(
    dict(rid=np.r_[te.row_id.values, lr.row_id.values], nT=int(te_.sum()), D=D[o], settings=SET),
    f'out/dtr/{t}.pkl',
)
print(
    t,
    'done',
    f'{time.time()-t0:.0f}s',
    'rank correlation of the settings',
    np.round(pd.DataFrame(D).corr('spearman').values[0], 3).tolist(),
    flush=True,
)
