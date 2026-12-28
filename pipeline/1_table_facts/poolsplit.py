"""Pooled splits (k >= 100): fit rows = a random part of the pooled real rows (own rows + rows of related tables written as rows of t, one row per original), as large as a hidden fit set; reference = everything else, twins of own rows
in the related table included, plus the related table's likely-real test rows."""

import os
from common_i import *

_C = {}


def pool(t):
    if t not in _C:
        tr = pd.read_csv(ROOT / f'train/{t}.csv')
        D = tr[tr.label == 'real'].reset_index(drop=True)
        F = [c for c in D if c not in ('row_id', 'label')]
        if t == 'T17':
            import virt

            O, T, ok = virt.rows(t)
            f = lambda X: X[F].assign(label='real', row_id='v')[list(D.columns)]
            _C[t] = (D, f(O), np.full(len(O), -1), [('T09', f(T), ok)])
        else:
            P = pd.read_pickle(f'out/pool/{t}.pkl')
            f = lambda X: X[F].assign(label='real', row_id='v')[list(D.columns)]
            S = pd.concat([f(x[1]) for x in P['plus']], ignore_index=True)
            lk = np.concatenate([x[2] for x in P['plus']])
            T = []
            for u, X, rid in P['test']:
                te = load(u)[1]
                ok = np.isin(te.row_id.values, rid)
                full = pd.DataFrame(index=range(len(te)), columns=F, dtype=object)
                full.loc[np.where(ok)[0]] = X[F].values
                T.append((u, f(full), ok))
            for c in F:
                if pd.api.types.is_numeric_dtype(D[c]):
                    S[c] = S[c].astype(float)
                    for _, x, _o in T:
                        x[c] = x[c].astype(float)
            _C[t] = (D, S, lk, T)
    return _C[t]


def split(t, k):
    from semi import sem_mask

    D, S, lk, T = pool(t)
    n = len(D)
    rs = np.random.RandomState(100003 * (k % 1000) + int(t[1:]))
    cand = np.r_[np.arange(n), n + np.where(lk < 0)[0]]
    nA = int(round(n * (0.5 if k % 2 == 0 else 0.63)))
    a = rs.permutation(cand)[:nA]
    U = pd.concat([D, S], ignore_index=True)
    m = np.zeros(len(U), bool)
    m[a] = True
    kp = np.zeros(len(U), bool)
    w = np.where(m[n:])[0] + n
    kp[w[rs.rand(len(w)) < np.isin(np.arange(n), lk[lk >= 0]).mean()]] = True
    R = [U[~m | kp]] + [x[sem_mask(u, k) & ok] for u, x, ok in T]
    return U[m].reset_index(drop=True), pd.concat(R, ignore_index=True), D.iloc[:0]


if __name__ == '__main__':
    for t in ('T36', 'T23', 'T17'):
        D, S, lk, T = pool(t)
        A, R, H = split(t, 100)
        print(
            t,
            'own',
            len(D),
            'translated',
            len(S),
            'new',
            (lk < 0).sum(),
            'test rows',
            [(u, len(x), ok.sum()) for u, x, ok in T],
            '| fit rows',
            len(A),
            'of them own',
            (A.row_id != 'v').sum(),
            'reference',
            len(R),
            A.dtypes.astype(str).value_counts().to_dict(),
            R.isna().sum().sum(),
        )
