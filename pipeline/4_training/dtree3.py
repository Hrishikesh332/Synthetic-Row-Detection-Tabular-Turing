"""Detection trees with a larger pool of donors.  The splits f200-f219 and f260-f299 (and f220-f259 of the tables that got them after midnight, see prod.halved) take their donors from the released real rows and ONE half of the likely-real test rows; the trees that score the rows of the other half are trained on these splits too: none of the rows they score was a donor.
Otherwise as dtree.py: real against the mixture of the present generators, real examples = released rows and held-out likely-real test rows, four folds over the test rows, few rounds.  Inside both parts (ordinary splits, splits with more donors) real and synthetic rows have the same total weight; PWT = weight of the second part (.5 = half of everything).
python dtree2.py TABLES THREADS COMPO   -> out/dtr2/{t}.pkl (rid, D = log odds synthetic : real)     env NS, NSP synthetic rows per generator and fit in the two parts (350, 500), PK range of the splits (200-299), MINP least number per half (4), DOUT folder"""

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
        os.system(f'{sys.executable} -W ignore dtree3.py {t} {TH} {CO}')
    sys.exit()
t = T[0]
OUT_ = os.environ.get('DOUT', 'out/dtr2')
if os.path.exists(f'{OUT_}/{t}.pkl'):
    sys.exit()
OWN = os.environ.get('OWNTR')
if OWN:
    TR_, EV_, GR = OWN, 'x:f80,f81,f82,f83', os.environ['OWNGR'].split(',')
else:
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
from prod import halved, half

lo_, hi_ = [int(x) for x in os.environ.get('PK', '200-299').split('-')]
PWT = float(os.environ.get('PWT', 0.5))
ex = lambda g, k: (
    os.path.exists(f'fx_t/{t}_f{k}.npz') if g == 'base' else os.path.exists(f'{g}_t/{t}_f{k}_a.pkl')
)
NEED = [g for g in GR if g not in ('cdr', 'kdp', 'dgp', 'sbn')]
extb = lambda g, k: '@b' not in os.environ.get('SUPX', '') or (
    os.path.exists(f'fx_tb/{t}_f{k}.npz') if g == 'base' else os.path.exists(f'{g}_tb/{t}_f{k}_a.pkl')
)
PF = [k for k in range(lo_, hi_ + 1) if halved(t, k) and all(ex(g, k) and extb(g, k) for g in NEED)]
print(
    t,
    'splits with more donors',
    len(PF),
    'per half',
    [sum(k % 2 == h for k in PF) for h in (0, 1)],
    flush=True,
)
if min(sum(k % 2 == h for k in PF) for h in (0, 1)) < int(os.environ.get('MINP', 4)):
    raise SystemExit(f'{t}: too few splits with more donors')
TR_ = ';'.join(
    [TR_] + ['t' + ''.join('-' + g for g in GR if g not in NEED and not ex(g, k)) + f':f{k}' for k in PF]
)
NS = int(os.environ.get('NS', 350))
M, y, w, FO, EX, ES, FX_, N0 = rows_(t, spec(TR_), spec(EV_), GR, ['t'], 4, 0)
pr = np.asarray(pd.read_pickle(f'out/compo3_{CO}.pkl')[t]['pres'], float)
g = np.array([0 if x == 'real' else int(x[1]) for x in CL])[y]
sk = np.array([int(''.join(c for c in str(s).split(':')[1] if c.isdigit())) for s in rows_.si])
pl = (sk >= 200) & (sk < 300)
assert np.array_equal(
    half(t, len(load(t)[1])), np.asarray(FX_[0])[np.asarray(ES[0][2]).astype(str) == 'test'] % 2
)
use = [i for i in range(1, 10) if pr[i - 1] > 0.1 and (g == i).any()]
rs = np.random.RandomState(int(t[1:]))
idx = [np.where(g == 0)[0]]
for i in use:
    for part, ns in ((~pl, NS), (pl, int(os.environ.get('NSP', 500)))):
        z = np.where((g == i) & part)[0]
        idx.append(np.sort(rs.permutation(z)[: ns * len(np.unique(sk[z])) * (2 if i == 6 else 1)]))
idx = np.sort(np.concatenate(idx))
X = np.asarray(M[idx], dtype=np.float32)
g = g[idx]
FO = np.asarray(FO)[idx]
sk, pl = sk[idx], pl[idx]
print(
    t,
    X.shape,
    'real',
    int((g == 0).sum()),
    'of them held test rows',
    int((FO >= 0).sum()),
    'generators',
    use,
    'rows of splits with more donors',
    int(pl.sum()),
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


def weights(a):
    """total weight 1 for the real and 1 for the synthetic rows inside both parts; every present generator the same share"""
    W = np.zeros(len(g))
    for part, v in ((a & ~pl, 1 - PWT), (a & pl, PWT)):
        W[part & (g == 0)] = v / max((part & (g == 0)).sum(), 1)
        u = [i for i in use if (part & (g == i)).any()]
        for i in u:
            W[part & (g == i)] = v * pr[i - 1] / (part & (g == i)).sum() / sum(pr[j - 1] for j in u)
    return W / W[a].mean()


for f in range(4):
    a = (FO != f) & (~pl | (sk % 2 == f % 2))
    W = weights(a)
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
os.makedirs(OUT_, exist_ok=True)
o = np.r_[np.where(te_)[0], np.where(la)[0]]
assert la.sum() == len(lr)
pd.to_pickle(
    dict(rid=np.r_[te.row_id.values, lr.row_id.values], nT=int(te_.sum()), D=D[o], settings=SET),
    f'{OUT_}/{t}.pkl',
)
print(
    t,
    'done',
    f'{time.time()-t0:.0f}s',
    'rank correlation of the settings',
    np.round(pd.DataFrame(D).corr('spearman').values[0], 3).tolist(),
    flush=True,
)
