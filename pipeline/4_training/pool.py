"""Pooled in-table posterior: one LightGBM per table, trained on the copies and reference rows of all splits together, scores averaged over the splits.
python pool.py TAG SOURCE T36,T34 WORKERS   (SOURCE = a function below that returns {class: rows} for a split)"""

import sys, os, gc, time, warnings

warnings.filterwarnings('ignore')
sys.path[:0] = ['.']
from hypo import *
import tabturing.data as TD

RP = TF.real_parts
RW = '../work_g/rows/'
S6 = [
    'G5_raw',
    'G5_std',
    'G6_dd8k',
    'G7_arf',
    'G8_bw3',
    'G9_row',
    'G1_c2',
    'G1_c1',
    'G4_n20',
    'G4_n7',
    'G6_lr3',
    'G7_t100',
    'G8_bw5',
    'G2_va',
    'G2_vb',
    'G6_bl',
]
NEW = ['G3_tvr', 'G3_tvr900', 'G8_bw3s', 'G8_bw5s', 'G9_q100c']
CL = ['real'] + GENS + ['G6b']


def cls(m):
    return 'G6b' if m == 'G6_bl' else m[:2]


def s7(t, k, cat, n_ref):
    sp = ('0', '0f', '1', '1f')[k]
    out = []
    for m in S6 + NEW:
        if m == 'G9_row' and n_ref * 2.5 < 3000:
            continue
        for r in (0, 1):
            f = f'{RW}s2_{t}_{m}_{sp}.csv' if (r == 0 and m in S6) else f'{RW}s7_{t}_{m}_{sp}_r{r}.csv.gz'
            out.append((cls(m), pd.read_csv(f, dtype={c: str for c in cat})))
    return out


def argn(t, k):
    """G9 copies fitted on Kaggle (TabularARGN); every finished kernel output folder is searched."""
    import glob

    f = glob.glob(f'{SCR}kout_argn*/out/G9_argn_{t}_{k}.csv.gz')
    return f[0] if f else None


def pi(t, k, cat, n_ref, mechs=('G1a', 'G1b', 'G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8')):
    """New copies of prod.py (1200 rows per mechanism and split) plus TabularARGN rows; before those exist, the old G9 stand-ins."""
    out = []
    for m in mechs:
        D = pd.read_parquet(f'rows_i/{m}_{t}_{k}.parquet')
        if m[:2] == 'G6':
            b = D.pop('blown').values.astype(bool)
            out += [(c, D[x].reset_index(drop=True)) for c, x in (('G6', ~b), ('G6b', b)) if x.sum() >= 20]
        else:
            out.append((m[:2], D))
    f = argn(t, k)
    if f:
        out.append(('G9', pd.read_csv(f, dtype={c: str for c in cat})))
    else:
        sp = ('0', '0f', '1', '1f')[k % 4]
        out += [
            (
                'G9',
                pd.read_csv(
                    f'{RW}s2_{t}_G9_row_{sp}.csv' if m == 'G9_row' else f'{RW}s7_{t}_{m}_{sp}_r0.csv.gz',
                    dtype={c: str for c in cat},
                ),
            )
            for m in ('G9_row', 'G9_q100c')
            if not (m == 'G9_row' and n_ref * 2.5 < 3000)
        ]
    return out


def parts(t, k):
    return RP(t, k // 2, bool(k % 2))


def design(t, k, rows, H, te, L):
    A, R, _ = parts(t, k)
    fr = [('test', te), ('H', H)] + ([('L', L)] if len(L) else [])
    names = [f'{c}#{i}' for i, (c, _) in enumerate(rows)]
    info, X = matrix(t, R, fr + [(a, v) for a, (_, v) in zip(names, rows)])
    return info.part.values, info.label.values, X.astype(np.float32)


PAR = dict(P, n_estimators=500, num_leaves=31, learning_rate=0.05, min_child_samples=20, max_bin=127)


def run(t, tag, src, K, par=PAR, threads=1, seeds=(0,)):
    out = f'z/{tag}_{t}.pkl'
    if os.path.exists(out):
        return t
    t0 = time.time()
    tr, te, feats, num, cat = load(t)
    H = parts(t, 0)[2]
    L = tr[tr.label != 'real'].reset_index(drop=True)
    Xs = []
    Y = []
    PX = []
    for k in range(K):
        A, R, _ = parts(t, k)
        part, lab, X = design(t, k, src(t, k, cat, len(R)), H, te, L)
        pool = np.isin(lab, ['test', 'H', 'L']) & (part == 'X')
        trn = ~pool & ((part == 'R') | (part == 'X'))
        y = np.array(['real' if p == 'R' else l.split('#')[0] for p, l in zip(part[trn], lab[trn])])
        PX.append(X[pool])
        Xs.append(X[trn])
        Y.append(pd.Series(y).map({c: i for i, c in enumerate(CL)}).values)
    cols = [c for c in Xs[0] if all(c in x for x in Xs)]
    M = np.concatenate([x[cols].values for x in Xs])
    PX = [x[cols].values for x in PX]
    y = np.concatenate(Y)
    del Xs
    gc.collect()
    t1 = time.time()
    pr = np.unique(y)
    w = 1 / np.bincount(y, minlength=len(CL)).clip(1)[y]
    w[y == CL.index('G6b')] *= 0.5
    w /= w.mean()
    Pz = 0
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **dict(par, n_jobs=threads)).fit(M, y, sample_weight=w)
        for x in PX:
            q = np.zeros((len(x), len(CL)))
            q[:, m.classes_] = m.predict_proba(x)
            Pz = Pz + q / len(PX) / len(seeds)
    I = pd.concat(
        [te[['row_id']].assign(part='test', label='test'), H[['row_id']].assign(part='H', label='real')]
        + ([L[['row_id', 'label']].assign(part='L')] if len(L) else []),
        ignore_index=True,
    )[['row_id', 'part', 'label']]
    I.insert(0, 'table', t)
    Z = pd.concat([I, pd.DataFrame(Pz, columns=['zp_' + c for c in CL])], axis=1)
    Z.to_pickle(out + '.tmp')
    os.replace(out + '.tmp', out)
    print(t, tag, 'features %.0fs fit %.0fs rows %d x %d' % (t1 - t0, time.time() - t1, *M.shape), flush=True)
    return t


from sklearn.metrics import roc_auc_score

auc = lambda a, b: roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
REF = None


def auw(a, b, w):
    return roc_auc_score(
        np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b], sample_weight=np.r_[np.ones(len(a)), w]
    )


def evalz(Zs, T, verbose=True):
    """Zs: dict name -> function(table) giving a frame with zp_ columns. Detection L vs H; attribution: labelled g vs the test rows weighted by P(synthetic) and vs other labelled generators of the table."""
    res = []
    for t in T:
        for name, f in Zs.items():
            Z = f(t)
            z = [c for c in Z if c.startswith('zp_')]
            g_of = [c[3:5] for c in z]
            Pz = Z[z].values
            pr = Pz[:, [i for i, c in enumerate(z) if c == 'zp_real'][0]]
            G = np.column_stack([Pz[:, [i for i, c in enumerate(g_of) if c == g]].sum(1) for g in GENS])
            C = G / (G.sum(1, keepdims=True) + 1e-9)
            L = (Z.part == 'L').values
            H = (Z.part == 'H').values
            TS = (Z.part == 'test').values
            Q = REF(t) if REF is not None else None
            for g in sorted(set(Z.label[L])):
                m = L & (Z.label == g).values
                o = L & (Z.label != g).values
                j = GENS.index(g)
                res.append(
                    (
                        t,
                        g,
                        name,
                        auc(1 - pr[m], 1 - pr[H]),
                        auc(C[m, j], C[o, j]) if o.any() else np.nan,
                        np.log(C[m, j] + 1e-3).mean(),
                        (
                            auw(
                                C[m, j],
                                C[TS, j],
                                (1 - Q[:, 0] - Q[:, 1:10][:, j] - (Q[:, 10] if g == 'G6' else 0)).clip(0),
                            )
                            if Q is not None
                            else np.nan
                        ),
                    )
                )
    D = pd.DataFrame(res, columns=['t', 'g', 'name', 'det', 'att_in', 'logp', 'att_u'])
    S = D.groupby('name')[['det', 'att_in', 'logp']].mean().round(4)
    if verbose:
        print(S.to_string())
        print(D.pivot_table(index='g', columns='name', values='det').round(3).to_string())
        print(D.pivot_table(index='g', columns='name', values='logp').round(2).to_string())
    return D


def z7(t):
    if os.path.exists(f'../work_g/z/s7m_{t}.pkl'):
        return pd.read_pickle(f'../work_g/z/s7m_{t}.pkl')
    Q = [pd.read_pickle(f'../work_g/z/s7_{t}_{s}.pkl').fillna(0) for s in ('0', '0f', '1', '1f')]
    z = [c for c in Q[0] if c.startswith('zp_')]
    Z = Q[0].copy()
    Z[z] = np.mean([q[z].values for q in Q], 0)
    return Z


if __name__ == '__main__':
    from joblib import Parallel, delayed

    tag, src, T, W = sys.argv[1], globals()[sys.argv[2]], sys.argv[3].split(','), int(sys.argv[4])
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    Parallel(W)(delayed(run)(t, tag, src, K) for t in T)
    evalz({'s7 (v17)': z7, tag: lambda t: pd.read_pickle(f'z/{tag}_{t}.pkl')}, T)
