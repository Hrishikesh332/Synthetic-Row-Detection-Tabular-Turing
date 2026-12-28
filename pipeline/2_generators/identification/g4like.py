"""Which tree settings reproduce the labelled rows of generator 4?  Many rows of every variant (own fit sets), multi-class trees over the variants with folds over fits on plain values + linked-pair features, mean log probability of the 50 labelled rows per variant relative to the current copies (variant 0).
python out/g4like.py TABLES FITS WORKERS THREADS [SET]      env G=4 generator of the labelled rows"""

import sys, os

A1 = sys.argv[1:]
sys.argv = ["x"]
sys.path.insert(0, "out")
import g4code as C
from g4code import *
import lightgbm as lgb

r = 'rand'
SETS = {
    'a': {
        'onehot20': dict(leaf=20, enc='onehot', order=r),
        'code20': dict(leaf=20, enc='code', order=r, shuf=True),
        'code30': dict(leaf=30, enc='code', order=r, shuf=True),
        'code15': dict(leaf=15, enc='code', order=r, shuf=True),
        'code20 d8': dict(leaf=20, enc='code', order=r, depth=8, shuf=True),
        'code20 d5': dict(leaf=20, enc='code', order=r, depth=5, shuf=True),
        'code20 nat': dict(leaf=20, enc='code', order='nat', shuf=True),
        'onehot30': dict(leaf=30, enc='onehot', order=r),
        'code20 boot': dict(leaf=20, enc='code', order=r, shuf=True, boot=True),
        'code10 d5': dict(leaf=10, enc='code', order=r, depth=5, shuf=True),
    }
}
SETS['r'] = {
    'onehot20': dict(leaf=20, enc='onehot', order=r),
    'onehot20 rare': dict(leaf=20, enc='onehot', order=r, rare=1),
    'code20': dict(leaf=20, enc='code', order=r, shuf=True),
    'code20 rare': dict(leaf=20, enc='code', order=r, shuf=True, rare=1),
    'code30 rare': dict(leaf=30, enc='code', order=r, shuf=True, rare=1),
    'code15 rare': dict(leaf=15, enc='code', order=r, shuf=True, rare=1),
    'code25 rare': dict(leaf=25, enc='code', order=r, shuf=True, rare=1),
}
SETS['g7'] = {
    'arf10': dict(fun='arf'),
    'arf10 shuf': dict(fun='arf', shuf=True),
    'arf10 shuf rare': dict(fun='arf', shuf=True, rare=1),
    'arf7 shuf rare': dict(fun='arf', shuf=True, rare=1, leaf=7),
    'arf14 shuf rare': dict(fun='arf', shuf=True, rare=1, leaf=14),
}
SETS['g5'] = {
    'mix': dict(fun='sm', k=5, catmode='rand', catw='nc', scale='raw'),
    'lam': dict(fun='sm', k=5, catmode='lam', catw='nc', scale='raw'),
    'rand std': dict(fun='sm', k=5, catmode='rand'),
    'mode': dict(fun='sm', k=5, catmode='mode', catw='nc', scale='raw'),
    'thr': dict(fun='sm', k=5, catmode='thr', catw='nc', scale='raw'),
    'base': dict(fun='sm', k=5, catmode='base', catw='nc', scale='raw'),
    'coin': dict(fun='sm', k=5, catmode='coin', catw='nc', scale='raw'),
}
SETS['g1'] = {
    'w.047 e.2': dict(fun='pert', w=0.0475, shape='g', eps=0.2),
    'w.04 e.2': dict(fun='pert', w=0.04, shape='g', eps=0.2),
    'w.055 e.2': dict(fun='pert', w=0.055, shape='g', eps=0.2),
    'w.047 e.15': dict(fun='pert', w=0.0475, shape='g', eps=0.15),
    'w.047 e.25': dict(fun='pert', w=0.0475, shape='g', eps=0.25),
    'unif .08': dict(fun='pert', w=0.08, shape='u', eps=0.2),
}
SETS['g7u'] = {
    'arf10': dict(fun='arf'),
    'arf7': dict(fun='arf', leaf=7),
    'arf14': dict(fun='arf', leaf=14),
    'arf20': dict(fun='arf', leaf=20),
    'arf10 rare': dict(fun='arf', shuf=True, rare=1),
    'arf10 i1': dict(fun='arf', iters=1),
}
_s = dict(fun='sm', catw='nc', scale='raw')
SETS['g5u'] = {
    'mix': dict(_s, k=5, catmode='rand'),
    'k3': dict(_s, k=3, catmode='rand'),
    'k8': dict(_s, k=8, catmode='rand'),
    'k12': dict(_s, k=12, catmode='rand'),
    'rand std': dict(fun='sm', k=5, catmode='rand'),
    'base': dict(_s, k=5, catmode='base'),
    'lam': dict(_s, k=5, catmode='lam'),
}
SETS['g1u'] = {
    'w.047 e.2': dict(fun='pert', w=0.0475, shape='g', eps=0.2),
    'w.035 e.2': dict(fun='pert', w=0.035, shape='g', eps=0.2),
    'w.06 e.2': dict(fun='pert', w=0.06, shape='g', eps=0.2),
    'w.047 e.1': dict(fun='pert', w=0.0475, shape='g', eps=0.1),
    'w.047 e.3': dict(fun='pert', w=0.0475, shape='g', eps=0.3),
    'unif .08': dict(fun='pert', w=0.08, shape='u', eps=0.2),
}
_p = lambda w, sh='g', e=0.2, **k: dict(fun='pert', w=w, shape=sh, eps=e, **k)
SETS['g1w'] = {
    'g.0475': _p(0.0475),
    'g.03': _p(0.03),
    'g.035': _p(0.035),
    'g.04': _p(0.04),
    'v.07': _p(0.07, 'v'),
    'v.1': _p(0.1, 'v'),
    'v.15': _p(0.15, 'v'),
    'v.2': _p(0.2, 'v'),
    'u.06': _p(0.06, 'u'),
}
SETS['g1s'] = {
    'g.035': _p(0.035),
    'u.05': _p(0.05, 'u'),
    'u.055': _p(0.055, 'u'),
    'u.06': _p(0.06, 'u'),
    'u.065': _p(0.065, 'u'),
    'u.07': _p(0.07, 'u'),
    'l.035': _p(0.035, 'l'),
    'z.12': _p(0.12, 'z'),
    'b10': _p(10, 'b'),
    'b14': _p(14, 'b'),
}
SETS['g1e'] = {
    'e.2': _p(0.036),
    'e.15': _p(0.036, e=0.15),
    'e.25': _p(0.036, e=0.25),
    'e.3': _p(0.036, e=0.3),
    'e.35': _p(0.036, e=0.35),
    'uni.1': _p(0.036, e=0.1, cats='uni'),
    'uni.2': _p(0.036, e=0.2, cats='uni'),
}


def feats(R, num, cat):
    """plain values, for every pair of category columns the log lift of the combination, for every (number, category) pair with a strong link the position of the number inside the level"""
    n = len(R)
    Rc = {c: R[c].astype(str) for c in cat}
    sh = {c: Rc[c].value_counts(normalize=True) for c in cat}
    code = {c: {v: i for i, v in enumerate(sh[c].index)} for c in cat}
    prs = []
    for i, a in enumerate(cat):
        for b in cat[i + 1 :]:
            j = (Rc[a] + '|' + Rc[b]).value_counts() / n
            mi = sum(p * np.log(p / (sh[a][k.split('|')[0]] * sh[b][k.split('|')[1]])) for k, p in j.items())
            prs.append((mi, a, b, j))
    prs = sorted(prs, key=lambda x: -x[0])[:40]
    nc = []
    for a in num:
        y = R[a].values.astype(float)
        rk = pd.Series(y).rank().values / n
        for b in cat:
            g = pd.Series(rk).groupby(Rc[b].values)
            m = g.mean()
            w = sh[b].reindex(m.index)
            e = float((w * (m - 0.5) ** 2).sum() / (1 / 12))
            nc.append((e, a, b, {k: np.sort(v.values) for k, v in pd.Series(y).groupby(Rc[b].values)}))
    nc = sorted(nc, key=lambda x: -x[0])[:25]
    nc = [x for x in nc if x[0] > 0.05]
    rr = (
        np.corrcoef(np.column_stack([pd.Series(R[a].values.astype(float)).rank().values for a in num]).T)
        if len(num) > 1
        else np.ones((1, 1))
    )
    nn = sorted([(-abs(rr[i, j]), i, j) for i in range(len(num)) for j in range(i)])[:25]
    srt = {a: np.sort(R[a].values.astype(float)) for a in num}

    def f(S):
        o = [S[a].values.astype(float) for a in num] + [
            S[c].astype(str).map(code[c]).fillna(-1).values.astype(float) for c in cat
        ]
        Sc = {c: S[c].astype(str) for c in cat}
        tot = np.zeros(len(S))
        unk = np.zeros(len(S))
        for mi, a, b, j in prs:
            p = (Sc[a] + '|' + Sc[b]).map(j).fillna(0).values
            l = np.log(
                (p * n + 0.3)
                / n
                / (Sc[a].map(sh[a]).fillna(1 / n).values * Sc[b].map(sh[b]).fillna(1 / n).values)
            )
            o.append(l)
            tot += np.minimum(l, 0)
            unk += p == 0
        for e, a, b, d in nc:
            x = S[a].values.astype(float)
            k = Sc[b].values
            q = np.full(len(S), -1.0)
        for e, a, b, d in nc:
            x = S[a].values.astype(float)
            k = Sc[b].values
            q = np.full(len(S), -1.0)
            for lv, v in d.items():
                i = np.where(k == lv)[0]
                q[i] = (np.searchsorted(v, x[i], 'left') + np.searchsorted(v, x[i], 'right')) / 2 / len(v)
            o.append(q)
        U = {
            a: (
                np.searchsorted(srt[a], S[a].values.astype(float), 'left')
                + np.searchsorted(srt[a], S[a].values.astype(float), 'right')
            )
            / 2
            / n
            for a in num
        }
        for c_, i, j in nn:
            o.append(U[num[i]] - np.sign(rr[i, j]) * U[num[j]] - (0 if rr[i, j] > 0 else 1))
        return np.column_stack(o + [tot, unk]).astype(np.float32)

    return f


def run(t, VS, K, W, TH, g=4, rows=1500):
    tr, R, num, cat, h = setup(t)
    L = tr[tr.label == 'G%d' % g]
    f = feats(R, num, cat)
    J = [(v, s) for v in VS for s in range(K)]
    X = Parallel(W)(delayed(fit)(t, VS[v], s) for v, s in J)
    names = list(VS)
    F = [f(x.iloc[:rows]) for x in X]
    Y = np.concatenate([np.full(len(z), names.index(v)) for (v, s), z in zip(J, F)])
    S = np.concatenate([np.full(len(z), s) for (v, s), z in zip(J, F)])
    F = np.vstack(F)
    FL = f(L)
    P = np.zeros((len(L), len(names)))
    q = np.zeros((len(F), len(names)))
    for k in range(4):
        a = S % 4 != k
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
                num_threads=TH,
                seed=k,
            ),
            lgb.Dataset(F[a], label=Y[a]),
            int(os.environ.get('NRD', '120')),
        )
        P += np.log(b.predict(FL)) / 4
        q[~a] = np.log(b.predict(F[~a]))
    P = P - P[:, :1]
    q = q - q[:, :1]
    return t, len(L), P, {v: q[Y == i].mean(0) for i, v in enumerate(names)}


if __name__ == '__main__':
    VS = SETS[A1[4] if len(A1) > 4 else 'a']
    TOT = 0
    EX = {v: 0 for v in VS}
    for t in A1[0].split(','):
        t, n, P, q = run(t, VS, int(A1[1]), int(A1[2]), int(A1[3]), int(os.environ.get('G', '4')))
        TOT = TOT + P.sum(0)
        print(
            t,
            'labelled',
            n,
            'log likelihood against',
            list(VS)[0],
            ' '.join(f'{v} {x:+.1f}±{s:.1f}' for v, x, s in zip(VS, P.sum(0), P.std(0) * np.sqrt(n))),
            flush=True,
        )
        for v in VS:
            EX[v] = EX[v] + q[v] * n
    print('sum  ', ' '.join(f'{v} {x:+.1f}' for v, x in zip(VS, TOT)))
    print('expected if the variant were true (row = truth):')
    for v in VS:
        print('   %-12s' % v, ' '.join(f'{u} {x:+.1f}' for u, x in zip(VS, EX[v])))
