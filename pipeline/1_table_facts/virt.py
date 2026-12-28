"""Virtual fit rows: real rows of a sibling table that has every column of t, written on t's own number grids. Used as new, independent fit halves: copies fitted on them, all own real rows as reference.
virt.rows(t): mapped released real rows; virt.chunk(t,i): i-th disjoint chunk of the size of a hidden fit set"""

from common_i import *
from tabturing.copies.grids import table_grids, round_to_grid

SRC = {'T17': 'T09'}
SIZE = {'T17': 1896}
_C = {}


def rows(t):
    if t in _C:
        return _C[t]
    from sibmap import mapped

    u = SRC[t]
    M = pd.read_pickle(f'out/sibmap2/{t}_{u}.pkl')
    tr, te, F, num, cat = load(t)
    O = M['rows'][F].copy()
    T = M['test'][F].copy()
    ok = O.notna().all(axis=1) & ~(O[cat] == 'L_OTHER').any(axis=1)
    O = O[ok].reset_index(drop=True)
    lo, hi = tr[tr.label == 'real'][num].min(), tr[tr.label == 'real'][num].max()
    O = round_to_grid(O, num, cat, table_grids(t))[F].reset_index(drop=True)
    ok = T.notna().all(axis=1) & ~(T[cat] == 'L_OTHER').any(axis=1)
    T = round_to_grid(T, num, cat, table_grids(t))[F]
    _C[t] = (O, T, ok.values)
    return _C[t]


def chunk(t, i):
    O = rows(t)[0]
    p = np.random.RandomState(4242).permutation(len(O))
    n = SIZE[t]
    q = p[i * n : (i + 1) * n]
    m = np.ones(len(O), bool)
    m[q] = False
    return O.iloc[q].reset_index(drop=True), O[m].reset_index(drop=True)


def plus(t, k, S):
    """mapped released rows S plus the sibling's likely-real test rows (each joins with probability p(real), drawn per split)"""
    from semi import sem_mask

    O, T, ok = rows(t)
    m = sem_mask(SRC[t], k) & ok
    return pd.concat([S, T[m]], ignore_index=True)


if __name__ == '__main__':
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score as ra

    for t in SRC:
        O, T, ok = rows(t)
        tr, te, F, num, cat = load(t)
        R = tr[tr.label == 'real'][F].reset_index(drop=True)
        print(t, 'mapped rows', len(O), 'test rows', ok.mean().round(3))
        G = table_grids(t)
        for c in num:
            v = R[c].value_counts(normalize=True)
            w = O[c].round(6).map(R[c].round(6).value_counts(normalize=True))
            print(
                '  ',
                c,
                'distinct own',
                R[c].nunique(),
                'mapped',
                O[c].nunique(),
                'share of mapped values seen among own values %.2f, own halves %.2f'
                % (
                    w.notna().mean(),
                    pd.Series(R[c].values[::2]).round(6).isin(set(R[c].values[1::2].round(6))).mean(),
                ),
                'range own',
                R[c].min(),
                R[c].max(),
                'mapped',
                O[c].min(),
                O[c].max(),
                'outside %.4f' % ((O[c] < R[c].min()) | (O[c] > R[c].max())).mean(),
            )

        def fe(D):
            X = pd.DataFrame(
                {
                    c: (D[c] if c in num else pd.Categorical(D[c], categories=sorted(R[c].unique())).codes)
                    for c in F
                }
            )
            for c in num:
                X[c + '_cnt'] = D[c].round(6).map(R[c].round(6).value_counts()).fillna(0)
                X[c + '_dig'] = (D[c].abs() * 1e6).round() % 1000
            return X

        X = pd.concat([fe(R), fe(O)], ignore_index=True)
        y = np.r_[np.ones(len(R)), np.zeros(len(O))]
        for nm, cols in (('values', F), ('all incl. digits', [c for c in X if not c.endswith('_cnt')])):
            p = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
                p[b] = (
                    lgb.LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.03,
                        num_leaves=15,
                        min_child_samples=30,
                        colsample_bytree=0.6,
                        subsample=0.7,
                        subsample_freq=1,
                        verbose=-1,
                        n_jobs=4,
                    )
                    .fit(X[cols].iloc[a], y[a])
                    .predict_proba(X[cols].iloc[b])[:, 1]
                )
            print('   classifier own against mapped rows,', nm, 'AUC %.3f' % ra(y, p))
