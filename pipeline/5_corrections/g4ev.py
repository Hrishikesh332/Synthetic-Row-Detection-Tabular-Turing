"""Evidence in the unlabelled synthetic test rows for other settings of generator 4: LR_i = p(x|variant)/p(x|current copies) from multi-class trees over the variants, sum_i w_i log(1-pi_i+pi_i LR_i) with pi_i = P(G4 | row) of the finished run; next to it the value expected if the current copies / the variant were true.
python out/g4ev.py COMPO RUN TABLES FITS WORKERS SET"""

import sys, os

A2 = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, 'out')
import g4like as G
from g4like import *

r = 'rand'
G.SETS['f'] = {
    'onehot20': dict(leaf=20, enc='onehot', order=r),
    'code20': dict(leaf=20, enc='code', order=r, shuf=True),
    'code20 rare': dict(leaf=20, enc='code', order=r, shuf=True, rare=1),
    'code20 names': dict(leaf=20, enc='code', order=r),
}
G.SETS['o'] = {
    'onehot20': dict(leaf=20, enc='onehot', order=r),
    'code20': dict(leaf=20, enc='code', order=r, shuf=True),
    'code30': dict(leaf=30, enc='code', order=r, shuf=True),
    'code20 names': dict(leaf=20, enc='code', order=r),
}


def ev(t, CO, RUN, VS, K, g=4, rows=1200):
    tr, R, num, cat, h = setup(t)
    te = load(t)[1]
    Kc = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
    c = np.asarray(Kc['n'], float)
    S = float(Kc['S'])
    nT = len(te)
    if c[g - 1] < 10:
        return None
    H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
    h_ = pd.DataFrame(np.asarray(H[1]), index=H[0]).loc['test']
    h_ = h_[~h_.index.duplicated()].reindex(te.row_id.values).values
    q_ = h_ + np.log(np.maximum(np.r_[nT - S, c], 1e-3) / nT)
    P = np.exp(q_ - np.logaddexp.reduce(q_, 1)[:, None])
    f = feats(R, num, cat)
    J = [(v, s) for v in VS for s in range(K)]
    names = list(VS)
    F = []
    Y = []
    Z = []
    for v, s in J:
        x = f(fit(t, VS[v], s).iloc[:rows])
        F.append(x)
        Y.append(np.full(len(x), names.index(v)))
        Z.append(np.full(len(x), s))
    F = np.vstack(F)
    Y = np.concatenate(Y)
    Z = np.concatenate(Z)
    X = f(te)
    lb = tr[tr.label != 'real']
    XL = f(lb) if len(lb) else None
    AL = np.zeros((len(lb), len(names)))
    A = np.zeros((nT, len(names)))
    q = np.zeros((len(F), len(names)))
    for k in range(4):
        a = Z % 4 != k
        b = lgb.train(
            dict(
                objective='multiclass',
                num_class=len(names),
                num_leaves=15,
                learning_rate=0.05,
                min_data_in_leaf=80,
                feature_fraction=0.4,
                bagging_fraction=0.6,
                bagging_freq=1,
                lambda_l2=30,
                verbose=-1,
                num_threads=1,
                seed=k,
            ),
            lgb.Dataset(F[a], label=Y[a]),
            120,
        )
        A += np.log(b.predict(X)) / 4
        AL += np.log(b.predict(XL)) / 4 if len(lb) else 0
        q[~a] = np.log(b.predict(F[~a]))
    A -= A[:, :1]
    AL -= AL[:, :1]
    q -= q[:, :1]
    os.makedirs('out/g4llr', exist_ok=True)
    pd.to_pickle(
        dict(names=names, test=te.row_id.values, A=A, lab=lb.row_id.values, label=lb.label.values, AL=AL),
        f"out/g4llr/{os.environ.get('TAGL','f')}_{t}.pkl",
    )
    p = P[:, g]
    rs = np.random.RandomState(0)
    o = []
    e = lambda LR, pi: np.log1p(pi * (np.exp(LR) - 1)).sum()
    for j in range(1, len(names)):
        sim = []
        for tru in (0, j):
            v = []
            pool = q[Y == tru][:, j]
            for _ in range(60):
                z = rs.rand(nT) < p
                L = np.where(z, pool[rs.randint(0, len(pool), nT)], A[:, j])
                v.append(e(L, p))
            sim.append(np.mean(v))
            sd = np.std(v)
        o.append((e(A[:, j], p), sim[0], sim[1], sd))
    return t, c[g - 1], o, names


if __name__ == '__main__':
    CO, RUN, T, K, W, SET = A2
    VS = G.SETS[SET]
    R = Parallel(int(W), batch_size=1)(
        delayed(ev)(t, CO, RUN, VS, int(K), int(os.environ.get('G', '4'))) for t in T.split(',')
    )
    tot = 0
    for x in R:
        if x is None:
            continue
        t, n, o, names = x
        print(
            t,
            'rows %3.0f' % n,
            ' | '.join(
                '%s %+5.1f (old true %+5.1f, new true %+5.1f, sd %.1f)' % (v, *z)
                for v, z in zip(names[1:], o)
            ),
            flush=True,
        )
        tot = tot + np.array(o)
    print(
        'sum',
        ' | '.join(
            '%s %+5.1f (old true %+5.1f, new true %+5.1f)' % (v, *z[:3]) for v, z in zip(names[1:], tot)
        ),
    )
