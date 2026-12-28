"""LightGBM posterior per table on cached features, pooled over splits. python fit.py TAG KS GROUPS WORKERS [TABLES]
GROUPS: comma list out of base, cde (tags a,b), icl. Saves z/{TAG}_{t}.pkl like pool.py"""

import sys
from pool import *
from prod import halves, FULL

FX = os.environ.get('FX', 'fx')
PRE = 'f' if FULL else ''
ES = int(os.environ.get('TREES', 400))
LV = int(os.environ.get('LEAVES', 31))
NPER = int(os.environ.get('NPER', 700))


def cl_of(a, b):
    return (
        'real'
        if a in ('R', 'A', 'H')
        else 'G6b' if (b or a == 'o_G6_bl') else (a[2:4] if a.startswith('o_') else a[:2])
    )


DROP = [x for x in os.environ.get('DROP', '').split(',') if x]


def baseX(z):
    if 'X' in z.files:
        return z['X']
    X = np.zeros((len(z['src']), len(z['big'])), np.float32)
    b = z['big']
    X[:, ~b] = z['X16']
    v = z['X32']
    X[:, b] = np.where(np.abs(v) < 6e4, v.astype(np.float16).astype(np.float32), v)
    return X


_DP = {}


def dif(t, X, names):
    """differences of the ranks of dependent number columns (sum minus one where the dependence is negative), made from the ten linear pieces of the group raw; pairs = the 60 strongest rank correlations among the released real rows"""
    if t not in _DP:
        from scipy.stats import spearmanr

        tr, te, feats, num, cat = load(t)
        R = tr[tr.label == 'real']
        c = [x for x in feats if f'rw_{x}_9' in names]
        q = []
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                r = spearmanr(R[c[i]], R[c[j]], nan_policy='omit')[0]
                q.append((abs(r) if r == r else 0.0, c[i], c[j], 1.0 if r > 0 else -1.0))
        _DP[t] = sorted(q, reverse=True)[: int(os.environ.get('DIFK', 60))]
    ix = {n: i for i, n in enumerate(names)}
    u = {}
    for _, a, b, s in _DP[t]:
        for c in (a, b):
            if c not in u:
                u[c] = X[:, [ix[f'rw_{c}_{i}'] for i in range(10)]].mean(1)
    D = [(u[a] - u[b] if s > 0 else u[a] + u[b] - 1) for _, a, b, s in _DP[t]]
    return (np.column_stack(D).astype(np.float32) if D else np.zeros((len(X), 0), np.float32)), [
        f'df_{a}_{b}' for _, a, b, s in _DP[t]
    ]


def block(t, k, groups):
    z = np.load(f'{FX}/{t}_{PRE}{k}.npz')
    src = z['src']
    cols = list(z['cols'])
    X = [baseX(z)] if 'base' in groups else []
    names = cols if 'base' in groups else []
    full = np.ones(len(src), bool)
    for g, d in (
        ('cde', os.environ.get('CDE', 'cde_i')),
        ('cdr', os.environ.get('CDR', 'cdr_t')),
        ('cds', os.environ.get('CDS', 'cds_t')),
        ('icr', os.environ.get('ICR', 'icr_t')),
        ('ari', os.environ.get('ARI', 'ari_t')),
        ('gpr', os.environ.get('GPR', 'gpr_t')),
        ('dgp', os.environ.get('DGP', 'dgp_t')),
        ('kdp', os.environ.get('KDP', 'kdp_t')),
        ('sbn', os.environ.get('SBN', 'sbn_t')),
        ('pkd', os.environ.get('PKD', 'pkd_t')),
        ('flr', os.environ.get('FLR', 'flr_t')),
        ('icl', os.environ.get('ICL', 'icl_i')),
        ('lik', os.environ.get('LIK', 'lik_u')),
        ('twn', os.environ.get('TWN', 'twn_u')),
        ('xtb', os.environ.get('XTB', 'xtb_u')),
        ('gll', os.environ.get('GLL', 'gll_l')),
        ('coc', os.environ.get('COC', 'coc_a')),
        ('rel', os.environ.get('REL', 'rel_b')),
        ('g2l', os.environ.get('G2L', 'g2l_a')),
        ('sib', os.environ.get('SIB', 'sib_a')),
        ('sbc', os.environ.get('SBC', 'sbc_a')),
        ('nn2', os.environ.get('NN2', 'nn2_a')),
        ('ex1', os.environ.get('EX1', 'ex1_a')),
        ('ex2', os.environ.get('EX2', 'ex2_a')),
        ('raw', os.environ.get('RAW', 'raw_a')),
        ('dgn', os.environ.get('DGN', 'dgn_a')),
        ('dg9', os.environ.get('DG9', 'dg9_a')),
        ('dg1', os.environ.get('DG1', 'dg1_a')),
        ('hp', os.environ.get('HP', 'hp_a')),
        ('dg3', os.environ.get('DG3', 'dg3_a')),
        ('dg5', os.environ.get('DG5', 'dg5_a')),
        ('odd', os.environ.get('ODD', 'odd_a')),
        ('dgs', os.environ.get('DGS', 'dgs_a')),
        ('gpf', os.environ.get('GPF', 'gpf_a')),
        ('arl', os.environ.get('ARL', 'arl_n')),
        ('own', os.environ.get('OWN', 'own_n')),
        ('ard', os.environ.get('ARD', 'ard_t')),
    ):
        if g not in groups:
            continue
        C = {}
        for tag in ('a', 'b', 'c'):
            f = f'{d}/{t}_{PRE}{k}_{tag}.pkl'
            if os.path.exists(f):
                o = pd.read_pickle(f)
                C.update({a: v for a, v in o.items() if a not in C})
        E = np.full((len(src), C['test'].shape[1]), np.nan, np.float32)
        ok = np.zeros(len(src), bool)
        for a in np.unique(src):
            w = np.where(src == a)[0]
            if a in C:
                v = (
                    C[a] if C[a].shape[1] == C['test'].shape[1] else C[a].reindex(columns=C['test'].columns)
                ).values
                m = min(len(w), len(v))
                E[w[:m]] = v[:m]
                ok[w[:m]] = (
                    np.isfinite(v[:m]).any(1)
                    if g in ('cde', 'cdr', 'cds', 'icr', 'sbc', 'dgp', 'ard')
                    else True
                )
        X.append(E)
        names = names + list(C['test'].columns)
        full &= ok
    X = np.hstack(X)
    if os.environ.get('DIF') == '1' and 'raw' in groups:
        D_, n_ = dif(t, X, names)
        X = np.hstack([X, D_])
        names = names + n_
    X = np.where(np.abs(X) < 6e4, X.astype(np.float16).astype(np.float32), X).astype(np.float32)
    keep = full | np.isin(src, ['test', 'H', 'L'])
    sk = [x for x in os.environ.get('SKIPF', '').split(',') if x]
    if os.environ.get('G7F') == '1' and str(k)[0] == 'f':
        import g7f

        if g7f.mixed(str(k)[1:]):
            w = np.where(src == 'G7')[0]
            assert len(w) <= 820
            keep[w] &= ~g7f.wrong(str(k)[1:], len(w))
    if os.environ.get('DROPH') == '1' and str(k)[0] == 'f':
        hid = set(
            (
                halves(t, 0, False)
                if int(str(k)[1:]) < 500 or int(str(k)[1:]) >= 1000
                else halves(t, int(str(k)[1:]) // 20 * 20 + 19 if int(str(k)[1:]) < 600 else 519, True)
            )[2].row_id
        )
        ra = halves(t, int(str(k)[1:]), True)[0].row_id.values
        w = np.where(src == 'A')[0]
        assert len(w) <= len(ra), (t, k, len(w), len(ra))
        keep[w[[ra[i] in hid for i in range(len(w))]]] = False
    if str(k)[0] == 'f' and 500 <= int(str(k)[1:]) < 700 and os.environ.get('ASUB'):
        import zlib
        from prod import halves as h_

        w = np.where(src == 'A')[0]
        keep[w] &= np.array(
            [
                zlib.crc32(('asub|' + str(r)).encode()) % 10000 < 1e4 * float(os.environ['ASUB'])
                for r in h_(t, int(str(k)[1:]), True)[0].row_id.values[: len(w)]
            ]
        )
    if str(k)[0] == 'f' and 500 <= int(str(k)[1:]) < 700 and os.environ.get('NOSEMA') == '1':
        from prod import halves as h_

        ti = set(load(t)[1].row_id)
        w = np.where(src == 'A')[0]
        keep[w] &= ~h_(t, int(str(k)[1:]), True)[0].row_id.isin(ti).values
    if str(k)[0] == 'f' and 200 <= int(str(k)[1:]) < 300:
        from prod import pool_A

        nr = len(pool_A(t, int(str(k)[1:]))[0])
        w = np.where(src == 'A')[0]
        keep[w[nr:]] = False
    if sk:
        c = [i for i, n in enumerate(names) if not any(n.startswith(x) for x in sk)]
        X = X[:, c]
        names = [names[i] for i in c]
    ss = [x for x in os.environ.get('SKIPS', '').split(',') if x]
    if ss:
        c = [i for i, n in enumerate(names) if not any(x in n for x in ss)]
        X = X[:, c]
        names = [names[i] for i in c]
    return X[keep], names, src[keep], z['blown'][keep]


def fit(t, tag, ks, groups, threads=1, trees=ES, seeds=tuple(range(int(os.environ.get('SEEDS', 1))))):
    out = f'z/{tag}_{t}.pkl'
    if os.path.exists(out):
        return
    t0 = time.time()
    tr, te, feats, num, cat = load(t)
    H = halves(t, ks[0])[2]
    L = tr[tr.label != 'real'].reset_index(drop=True)
    M, Y, PX = [], [], []
    N0 = None
    for k in ks:
        X, names, src, bl = block(t, k, groups)
        if N0 is None:
            N0 = names
        ix = [names.index(c) if c in names else -1 for c in N0]
        X = (
            np.column_stack([X[:, i] if i >= 0 else np.full(len(X), np.nan, np.float32) for i in ix])
            if names != N0
            else X
        )
        pool = np.isin(src, ['test', 'L'] + ([] if os.environ.get('HTRAIN') == '1' else ['H']))
        PX.append(X[np.concatenate([np.where(src == a)[0] for a in ('test', 'H', 'L')])])
        tn = ~pool & ~np.array([any(a.startswith(d) for d in DROP) for a in src])
        lab = np.array([cl_of(a, b) for a, b in zip(src[tn], bl[tn])])
        M.append(X[tn])
        Y.append(np.array([CL.index(c) for c in lab]))
    M = np.concatenate(M)
    y = np.concatenate(Y)
    n = np.bincount(y, minlength=len(CL))
    w = 1 / n.clip(1)[y]
    w[y == CL.index('G6b')] *= min(1, n[CL.index('G6b')] / max(n[CL.index('G6')], 1))
    w /= w.mean()
    Pz = 0
    t1 = time.time()
    nt = len(te)
    PLW = float(os.environ.get('PL', 0))
    folds = np.zeros(nt, int) - 1
    rounds = [None]
    if PLW > 0:
        from semi import post

        Q = post(t, CL, os.environ.get('PLTAG', 's7'))
        folds = np.random.RandomState(4321 + int(t[1:])).permutation(nt) % 2
        rounds = [0, 1]
    SR = float(os.environ.get('SEMR', 0))
    SF = int(os.environ.get('SEMF', 3))
    if SR > 0:
        sems = [np.load(f'{FX}/{t}_{PRE}{k}.npz')['sem'] for k in ks]
        folds = np.random.RandomState(777 + int(t[1:])).permutation(nt) % SF
        rounds = [('S', f) for f in range(SF)]
    acc = np.zeros((len(PX[0]), len(CL)))
    cnt = np.zeros(len(PX[0]))
    LW = float(os.environ.get('LAB', 0))
    nL = len(L)
    iL = np.arange(len(PX[0]) - nL, len(PX[0]))
    if LW > 0 and nL:
        fl = np.zeros(nL, int)
        rl = np.random.RandomState(99 + int(t[1:]))
        for g in L.label.unique():
            q = np.where(L.label.values == g)[0]
            fl[rl.permutation(q)] = np.arange(len(q)) % 5
        rounds = [('L', f) for f in range(5)]
    for s in seeds:
        for rd in rounds:
            Mx, yx, wx = M, y, w
            use = np.ones(len(PX[0]), bool)
            if isinstance(rd, tuple) and rd[0] == 'S':
                add = [x[:nt][s_ & (folds != rd[1])] for x, s_ in zip(PX, sems)]
                na = sum(map(len, add))
                wr = np.unique(w[y == 0])[0]
                Mx = np.concatenate([M] + add)
                yx = np.concatenate([y, np.zeros(na, int)])
                wx = np.concatenate([w, np.full(na, wr * SR)])
                wx[yx == 0] *= w[y == 0].sum() / wx[yx == 0].sum()
                use[:nt] = folds == rd[1]
            elif isinstance(rd, tuple):
                q = np.where(fl != rd[1])[0]
                yl = np.array([CL.index(g) for g in L.label.values[q]])
                tot = np.bincount(y, w, len(CL))
                c = np.bincount(yl, minlength=len(CL))
                wl = (LW * tot / np.maximum(c, 1))[yl] / len(PX)
                Mx = np.concatenate([M] + [x[iL[q]] for x in PX])
                yx = np.concatenate([y] + [yl] * len(PX))
                wx = np.concatenate([w] + [wl] * len(PX))
                use[iL] = fl == rd[1]
            elif rd is not None:
                e = [(i, c) for i in np.where(folds != rd)[0] for c in range(len(CL)) if Q[i, c] > 0.05]
                ei, ec = np.array([a for a, _ in e]), np.array([b for _, b in e])
                ew = Q[ei, ec]
                tot = np.bincount(y, w, len(CL))
                pt = np.bincount(ec, ew, len(CL))
                ew = ew * (PLW * tot / np.maximum(pt, 5))[ec] / len(PX)
                Mx = np.concatenate([M] + [x[:nt][ei] for x in PX])
                yx = np.concatenate([y] + [ec] * len(PX))
                wx = np.concatenate([w] + [ew] * len(PX))
                use[:nt] = folds == rd
            m = lgb.LGBMClassifier(
                random_state=s,
                **dict(PAR, n_jobs=threads, n_estimators=trees, num_leaves=LV, colsample_bytree=0.3),
            ).fit(Mx, yx, sample_weight=wx)
            for x in PX:
                q = np.zeros((use.sum(), len(CL)))
                q[:, m.classes_] = m.predict_proba(x[use])
                acc[use] += q
            cnt[use] += len(PX)
    Pz = acc / cnt[:, None]
    I = pd.concat(
        [
            te[['row_id']].assign(part='test', label='test'),
            H[['row_id']].assign(part='H', label='real'),
            L[['row_id', 'label']].assign(part='L'),
        ],
        ignore_index=True,
    )[['row_id', 'part', 'label']]
    I.insert(0, 'table', t)
    pd.concat([I, pd.DataFrame(Pz, columns=['zp_' + c for c in CL])], axis=1).to_pickle(out + '.tmp')
    os.replace(out + '.tmp', out)
    print(t, tag, M.shape, 'load %.0fs fit %.0fs' % (t1 - t0, time.time() - t1), flush=True)


LABT = [
    f'T{i:02d}'
    for i in (
        36,
        22,
        16,
        17,
        23,
        27,
        34,
        26,
        13,
        11,
        6,
        28,
        19,
        12,
        2,
        25,
        10,
        21,
        5,
        18,
        30,
        7,
        29,
        15,
        33,
        35,
        4,
        37,
        31,
        8,
        38,
        20,
    )
]
if __name__ == '__main__':
    from joblib import Parallel, delayed

    tag, ks, groups, W = (
        sys.argv[1],
        [int(x) for x in sys.argv[2].split(',')],
        sys.argv[3].split(','),
        int(sys.argv[4]),
    )
    T = sys.argv[5].split(',') if len(sys.argv) > 5 else LABT
    Parallel(W)(delayed(fit)(t, tag, ks, groups) for t in T)
