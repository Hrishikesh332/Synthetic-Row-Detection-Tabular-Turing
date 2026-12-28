"""Per-table network ensemble on many splits, feature groups may be missing in some of them (missing = 0 plus an indicator).
python nx.py TAG KS EVK GROUPS TABLES     KS training splits, EVK splits kept out of the training whose copies are scored ('-' = none)
 -> z/{TAG}_{t}.pkl  (test, H, L rows, averaged over the training splits that have every group; NOPRED leaves splits out)    -> cv/{TAG}_{t}.pkl  {split: (src, blown, P)} incl. the test rows under that split's reference
env as in mlpf.py; LIM = rows kept per source in the splits of LIMK (prefix list), NEWW = weight of the rows of splits without the foundation-model features"""

import sys
from mlpf import *

GD = dict(
    cde=('CDE', 'cde_i'),
    cdr=('CDR', 'cdr_t'),
    cds=('CDS', 'cds_t'),
    icr=('ICR', 'icr_t'),
    ari=('ARI', 'ari_t'),
    gpr=('GPR', 'gpr_t'),
    dgp=('DGP', 'dgp_t'),
    kdp=('KDP', 'kdp_t'),
    sbn=('SBN', 'sbn_t'),
    pkd=('PKD', 'pkd_t'),
    flr=('FLR', 'flr_t'),
    coc=('COC', 'coc_a'),
    rel=('REL', 'rel_b'),
    gll=('GLL', 'gll_l'),
    raw=('RAW', 'raw_a'),
    dgn=('DGN', 'dgn_a'),
    sib=('SIB', 'sib_a'),
    sbc=('SBC', 'sbc_a'),
    g2l=('G2L', 'g2l_a'),
    stk=('STK', 'stk_a'),
    dg1=('DG1', 'dg1_a'),
    hp=('HP', 'hp_a'),
    dg9=('DG9', 'dg9_a'),
    dg3=('DG3', 'dg3_a'),
    odd=('ODD', 'odd_a'),
    dgs=('DGS', 'dgs_a'),
    gpf=('GPF', 'gpf_a'),
    arl=('ARL', 'arl_n'),
    own=('OWN', 'own_n'),
    dg5=('DG5', 'dg5_a'),
    ard=('ARD', 'ard_t'),
)


def has(t, k, g):
    return g == 'base' or os.path.exists(f"{os.environ.get(*GD[g])}/{t}_{k}_a.pkl")


SUP = [x.split(':') for x in os.environ.get('SUP', '').split(',') if x]


def one_blk(t, k, G):
    X, n, s, b = block(t, k, G)
    return X, n, s.astype(str), b


def blk(t, k, groups, SUP=None):
    """rows of a split with the groups that exist for it: X, names, src, blown, complete?"""
    import fit as _f

    SUP = globals()['SUP'] if SUP is None else SUP
    G = [g for g in groups if has(t, k, g)]
    X, n, s, b = one_blk(t, k, G)
    for q in SUP:
        S, so = q[0], q[1].split('+')
        if not os.path.exists(f'fx_{S}/{t}_{k}.npz'):
            continue
        keep = (_f.FX, {GD[g][0]: os.environ.get(GD[g][0]) for g in G if g != 'base'})
        _f.FX = f'fx_{S}'
        for g in G:
            if g != 'base':
                os.environ[GD[g][0]] = (
                    {'coc': 'coc', 'rel': 'rel', 'dgn': 'dgn', 'raw': 'raw', 'cde': 'cde', 'sib': 'sib'}.get(
                        g, g
                    )
                    + '_'
                    + S
                )
        try:
            H = [g for g in G if g == 'base' or os.path.exists(f"{os.environ[GD[g][0]]}/{t}_{k}_a.pkl")]
            X2, n2, s2, b2 = one_blk(t, k, H)
        finally:
            _f.FX = keep[0]
            for a, v in keep[1].items():
                os.environ[a] = v if v is not None else os.environ.pop(a, '')
        w = np.isin(s2, so)
        X2 = align(X2[w], n2, n)
        m = ~np.isin(s, so) if os.environ.get('SUPA') != '1' else np.ones(len(s), bool)
        X = np.concatenate([X[m], X2.astype(X.dtype)])
        s = np.r_[s[m], s2[w]]
        b = np.r_[b[m], b2[w]]
    return X, n, s, b, len(G) == len(groups)


def anchor(X, src, ok=None):
    """every feature on the normal-score scale of the TEST rows of the same split: the test rows are the same rows under every reference, so the scale no longer depends on the split (without this a linear model can tell from the inputs which split a real row comes from: fprint.py)"""
    from scipy.stats import norm as _n

    T = X[np.asarray(src).astype(str) == 'test']
    O = np.full(X.shape, np.nan, np.float32) if ok is None else np.array(X, dtype=np.float32)
    for j in range(X.shape[1]) if ok is None else np.where(ok)[0]:
        v = T[:, j]
        v = np.sort(v[np.isfinite(v)])
        if len(v) < 30:
            continue
        u, i, c = np.unique(v, return_index=True, return_counts=True)
        x = X[:, j]
        O[:, j] = np.where(
            np.isfinite(x), np.interp(x, u, _n.ppf(((i + c / 2) / len(v)).clip(0.0015, 0.9985))), np.nan
        )
    return O


def xblk(t, k, groups, S):
    """rows of a scoring pass in the folders fx_S, coc_S, .. (reference = all released real rows)"""
    import fit as _f

    keep = (_f.FX, {GD[g][0]: os.environ.get(GD[g][0]) for g in groups if g != 'base'})
    _f.FX = f'fx_{S}'
    for g in groups:
        if g != 'base':
            os.environ[GD[g][0]] = os.environ['ARIF'] if g == 'ari' and os.environ.get('ARIF') else f'{g}_{S}'
    try:
        X_, n_, s_, b_ = one_blk(t, k, [g for g in groups if has(t, k, g)])
    finally:
        _f.FX = keep[0]
        for a, v in keep[1].items():
            os.environ[a] = v if v is not None else os.environ.pop(a, '')
    for q in SUPX:
        S2, so = q[0].replace('@', S), q[1].split('+')
        if S == S2 or not os.path.exists(f'fx_{S2}/{t}_{k}.npz'):
            continue
        have = [g for g in groups if g == 'base' or os.path.exists(f'{g}_{S}/{t}_{k}_a.pkl')]
        miss = [g for g in have if g != 'base' and not os.path.exists(f'{g}_{S2}/{t}_{k}_a.pkl')]
        if miss:
            print('not replaced', t, k, S, '<-', S2, 'missing', miss, flush=True)
            continue
        sv = SUPX[:]
        SUPX.clear()
        try:
            X2, n2, s2, b2 = xblk(t, k, have, S2)
        finally:
            SUPX.extend(sv)
        so = [x for x in so if (s2 == x).any()]
        if not so:
            continue
        w = np.isin(s2, so)
        m = ~np.isin(s_, so)
        X_ = np.concatenate([X_[m], align(X2[w], n2, n_).astype(X_.dtype)])
        s_ = np.r_[s_[m], s2[w]]
        b_ = np.r_[b_[m], b2[w]]
    return X_, n_, s_, b_


SUPX = [x.split(':') for x in os.environ.get('SUPX', '').split(',') if x]


def key(x):
    return x if x[0] == 'f' else int(x)


if __name__ == '__main__':
    LABN = int(os.environ.get('LABN', 0))
    UNL = float(os.environ.get('UNL', 0))
    UNF = int(os.environ.get('UNF', 4))
    LABW = float(os.environ.get('LABW', 0))
    tag, ks, evk, groups, T = (
        sys.argv[1],
        [key(x) for x in sys.argv[2].split(',')],
        [] if sys.argv[3] == '-' else [key(x) for x in sys.argv[3].split(',')],
        sys.argv[4].split(','),
        sys.argv[5].split(','),
    )
    nop = os.environ.get('NOPRED', '').split(',')
    LIM = int(os.environ.get('LIM', 0))
    LIMA = int(os.environ.get('LIMA', 0))
    NEWW = float(os.environ.get('NEWW', 1))
    for t in T:
        out = f'z/{tag}_{t}.pkl'
        if os.path.exists(out):
            continue
        t0 = time.time()
        tr, te, *_ = load(t)
        hs = [k for k in ks if not isinstance(k, str)]
        H = halves(t, hs[0] if hs else 0)[2]
        L = tr[tr.label != 'real'].reset_index(drop=True)
        M, S, B, W0, PX, EX, ES, N0 = [], [], [], [], [], [], [], None
        FL = []
        Lf = np.zeros(len(L), int)
        for g in set(L.label):
            i = np.where(L.label == g)[0]
            Lf[np.random.RandomState(int(t[1:]) * 10 + int(g[1])).permutation(i)] = np.arange(len(i)) % max(
                LABN, 1
            )
        LX, UX = [], []
        Tf = np.random.RandomState(77 + int(t[1:])).permutation(len(te)) % UNF
        for k in sorted(ks + evk, key=lambda k: -sum(has(t, k, g) for g in groups)):
            if k in evk and os.environ.get('EVX'):
                X, names, src, bl = xblk(t, k, [g for g in groups if g != 'gll'], os.environ['EVX'])
                full = True
            else:
                X, names, src, bl, full = blk(
                    t,
                    k,
                    groups,
                    (
                        []
                        if (os.environ.get('SUPE') == '1' and k not in evk)
                        or (os.environ.get('SUPE') == '2' and k in evk)
                        else None
                    ),
                )
            N0 = N0 or names
            X = align(X, names, N0)
            if k in evk:
                q = ~np.char.startswith(src, 'o_') & (src != 'R') & (src != 'A')
                EX.append(X[q].astype(np.float32))
                ES.append((k, src[q], bl[q]))
                continue
            if full and str(k) not in nop:
                PX.append([X[src == a] for a in ('test', 'H', 'L')])
            tn = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                [any(a.startswith(d) for d in DROP) for a in src]
            )
            if LIM and isinstance(k, str) and int(k[1:]) >= 20:
                c = pd.Series(src).groupby(src).cumcount().values
                tn &= (c < LIM) | (src == 'A')
            if LIMA:
                c = pd.Series(src).groupby(src).cumcount().values
                tn &= (
                    c
                    < (
                        LIMA
                        if not np.char.startswith(src.astype(str), 'o_').any()
                        else np.where(np.char.startswith(src, 'o_'), int(LIMA / 3), LIMA)
                    )
                ) | (src == 'A')
            FL.append(full)
            if LABN and len(L):
                LX.append(X[src == 'L'])
            if UNL:
                UX.append(X[src == 'test'])
            M.append(X[tn])
            S.append(src[tn])
            B.append(bl[tn])
            W0.append(np.full(tn.sum(), 1.0 if full else NEWW))
        g6 = CL.index('G6b')
        nr = [len(x) for x in M]
        M = np.concatenate(M) if len(M) > 1 else M[0]
        w0 = np.concatenate(W0)
        y, _ = weights(np.concatenate(S), np.concatenate(B))

        def bal(y, w0):
            n = np.bincount(y, w0, minlength=len(CL))
            w = w0 / np.maximum(n, 1)[y]
            w[y == g6] *= min(1, n[g6] / max(n[CL.index('G6')], 1))
            return w / w.mean()

        cp = np.repeat([f for f in FL], nr)
        w = np.zeros(len(y))
        for c in (True, False):
            if (cp == c).any():
                w[cp == c] = bal(y[cp == c], w0[cp == c]) * w0[cp == c].mean()
        rw = float(os.environ.get('REALW', 1))
        if rw != 1:
            w[y == 0] *= rw
        fc = np.ones(len(CL))
        cwp = float(os.environ.get('CWP', 0))
        if cwp > 0:
            pr_ = pd.read_pickle(os.environ.get('COMPO', 'out/compo3_w2.pkl'))[t]['pres']
            fc[1:10] = np.maximum(pr_, cwp)
            fc[g6] = fc[6]
            w = w * fc[y]
        w /= w.mean()
        kw = {}
        if LABN and len(L):
            yl = np.array([CL.index(a) for a in L.label])
            W_ = np.bincount(y, w, minlength=len(CL))
            wl = (LABW * W_[yl] / np.bincount(yl, minlength=len(CL))[yl]) / len(LX)
            fo = np.r_[np.full(len(y), -1), np.tile(Lf, len(LX))]
            M = np.concatenate([M] + LX)
            y = np.r_[y, np.tile(yl, len(LX))]
            w = np.r_[w, np.tile(wl, len(LX))]
            w /= w.mean()
            fxs = [np.r_[np.full(len(x[0]) + len(x[1]), -1), Lf] for x in PX]
            for k, s_, b_ in ES:
                q = np.full(len(s_), -1)
                q[s_ == 'L'] = Lf
                fxs.append(q)
            kw = dict(fold=fo, fx=fxs, nf=LABN)
        if UNL:
            assert not LABN or LABN == UNF
            Q_ = pd.read_pickle(os.environ.get('COMPO', 'out/compo3_w2.pkl'))[t]
            pi = np.zeros(len(CL))
            pi[1:10] = np.maximum(Q_['n'], 0.02) / len(te)
            pi[0] = 1 - pi.sum()
            z_ = pd.read_pickle(f"z/{os.environ.get('PIZ','cb6')}_{t}.pkl")
            z_ = z_[z_.part == 'test'][['zp_' + c for c in CL]].values.clip(1e-9)
            q6 = pi[6]
            r6 = 0.3
            for _ in range(60):
                pi[6], pi[g6] = q6 * (1 - r6), q6 * r6
                e_ = z_ * pi / np.r_[np.ones(10), 0.5]
                e_ /= e_.sum(1, keepdims=True)
                r6 = float(np.clip(e_[:, g6].sum() / max(e_[:, [6, g6]].sum(), 1e-9), 0.002, 0.998))
            y0 = y[: len(np.concatenate(S))]
            V = np.bincount(y0, w[: len(y0)], minlength=len(CL))
            ms = V <= 0
            if ms.any():
                pi0 = pi.copy()
                pi[ms] = 0
                k_ = np.r_[False, np.ones(len(CL) - 1, bool)]
                pi[k_] *= pi0[k_].sum() / max(pi[k_].sum(), 1e-9)
                pi[ms] = 1e-9
                V[ms] = 1
                print(t, 'no copies of', [CL[i] for i in np.where(ms)[0]], flush=True)
            nre = (tr.label == 'real').sum() - (len(H) if os.environ.get('DROPH') == '1' else 0)
            VU = UNL * V[0] * len(te) / nre * (1 - 1 / UNF)
            nU = len(te) * len(UX)
            wU = UNL * V[0] / nre / len(UX)
            fo = kw.get('fold', np.full(len(y), -1))
            fxs = kw.get('fx') or [np.full(len(x[0]) + len(x[1]) + len(x[2]), -1) for x in PX] + [
                np.full(len(s_), -1) for (k, s_, b_) in ES
            ]
            for i_ in range(len(PX)):
                fxs[i_][: len(te)] = Tf
            for i_, (k, s_, b_) in enumerate(ES):
                fxs[len(PX) + i_][s_ == 'test'] = Tf
            M = np.concatenate([M] + UX)
            y = np.r_[y, np.full(nU, -1)]
            w = np.r_[w, np.full(nU, wU)]
            kw = dict(fold=np.r_[fo, np.tile(Tf, len(UX))], fx=fxs, nf=UNF, mixt=(pi, V, VU))
            print(
                t,
                'mixture rows',
                nU,
                'weight per row %.2f of a real one' % (wU / np.median(w[: len(y0)][y0 == 0])),
                'pi',
                pi.round(3).tolist(),
                flush=True,
            )
        t1 = time.time()
        XS = []
        if os.environ.get('XP'):
            for k in os.environ.get('XPK', 'f0').split(','):
                Xx, nx_, sx, _b = xblk(t, k, groups, os.environ['XP'])
                Xx = align(Xx, nx_, N0)
                XS.append(np.concatenate([Xx[sx == a] for a in ('test', 'L')]).astype(np.float32))
        P = train_predict(M, y, w, [np.concatenate(x) for x in PX] + EX + XS, len(CL), **kw)
        P = [(p / fc) / (p / fc).sum(1, keepdims=True) for p in P] if cwp > 0 else P
        C3 = [np.split(p, np.cumsum([len(v) for v in x])[:2]) for p, x in zip(P, PX)]
        if XS:
            Px = np.mean(P[-len(XS) :], 0)
            P = P[: -len(XS)]
            Ix = pd.concat(
                [te[['row_id']].assign(part='test', label='test'), L[['row_id', 'label']].assign(part='L')],
                ignore_index=True,
            )[['row_id', 'part', 'label']]
            Ix.insert(0, 'table', t)
            pd.concat([Ix, pd.DataFrame(Px, columns=['zp_' + c for c in CL])], axis=1).to_pickle(
                f'z/{tag}X_{t}.pkl'
            )
        if EX:
            pd.to_pickle(
                {k: (s, b, p.astype(np.float32)) for (k, s, b), p in zip(ES, P[len(PX) :])},
                f'cv/{tag}_{t}.pkl',
            )
        P = np.concatenate(
            [
                np.mean([c[0] for c in C3], 0),
                (
                    np.mean([c[1] for c in C3 if len(c[1]) == len(H)], 0)
                    if any(len(c[1]) == len(H) for c in C3)
                    else np.full((len(H), len(CL)), np.nan)
                ),
                np.mean([c[2] for c in C3], 0),
            ]
        )
        I = pd.concat(
            [
                te[['row_id']].assign(part='test', label='test'),
                H[['row_id']].assign(part='H', label='real'),
                L[['row_id', 'label']].assign(part='L'),
            ],
            ignore_index=True,
        )[['row_id', 'part', 'label']]
        I.insert(0, 'table', t)
        pd.concat([I, pd.DataFrame(P, columns=['zp_' + c for c in CL])], axis=1).to_pickle(out + '.tmp')
        os.replace(out + '.tmp', out)
        print(
            t,
            tag,
            M.shape,
            'complete rows %.2f' % (w0 == 1).mean(),
            'load %.0fs train %.0fs' % (t1 - t0, time.time() - t1),
            flush=True,
        )
