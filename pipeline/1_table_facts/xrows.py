"""Extra real rows. For tables whose relatives contain every one of their columns, the relatives' released real rows are written as rows of t (poolrows.translate / virt.rows) and serve as additional, distinct real examples (never as reference).
Rows that are the same original as an own row (training or test) are left out.   python xrows.py  -> out/vrows.pkl  {t: dict(rows, u, ui, keep)}
keep[u] = share of the own real rows that are found in u: an extra row stays findable in its own source table with this probability, so that extra rows are found among the relatives as often as own rows."""

import sys, os
from common_i import *

REL = {'T36': ['T23'], 'T17': ['T09']}
XN = {'T36': 500, 'T17': 1500}


def build(t):
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score as ra

    tr, te, F, num, cat = load(t)
    D = tr[tr.label == 'real'][F].reset_index(drop=True)
    out = []
    keep = {}
    for u in REL[t]:
        if t == 'T17':
            import virt

            X = virt.rows(t)[0][F].reset_index(drop=True)
            ui = np.arange(len(X))
            assert len(X) == (load(u)[0].label == 'real').sum()
            link = np.full(len(X), -1)
            keep[u] = 0.0
            hit = np.zeros(len(X), bool)
        else:
            from poolrows import translate

            O, miss, link, rid, na = translate(t, u)
            assert not miss
            X = O['rows'][F]
            keep[u] = float(np.mean(np.isin(np.arange(len(D)), link[link >= 0])))
            U = pd.concat([D, te[F], X], ignore_index=True)
            C = np.stack(
                [pd.factorize(U[c].astype(float).round(6) if c in num else U[c].astype(str))[0] for c in F], 1
            )
            n, m = len(D), len(te)
            sh = [
                float(np.mean((C[link[link >= 0], j] == C[n + m + np.where(link >= 0)[0], j])))
                for j in range(len(F))
            ]
            rel = [j for j in range(len(F)) if sh[j] >= 0.8]
            B = {}
            for a in range(n + m):
                B.setdefault(tuple(C[a, rel]), [0, 0])[int(a >= n)] += 1
            kx = [tuple(C[n + m + i, rel]) for i in range(len(X))]
            ea = np.array([B.get(q, [0, 0])[0] > 0 for q in kx])
            eb = np.array([B.get(q, [0, 0])[1] > 0 for q in kx])
            lk = link >= 0
            pr = lk[ea].mean()
            hit = lk | (eb & (np.random.RandomState(3).rand(len(X)) < pr))
            print(
                t,
                u,
                'equal shares',
                np.round(sh, 2).tolist(),
                'reliable columns',
                len(rel),
                '| equal to an own training row',
                ea.sum(),
                'of them linked %.2f' % pr,
                '| linked rows caught %.2f' % ea[lk].mean(),
                '| equal to an own test row',
                eb.sum(),
                'left out',
                (hit & ~lk).sum(),
            )
        ok = X.notna().all(axis=1).values & ~hit
        out.append((u, X[ok].reset_index(drop=True), np.where(ok)[0]))
    V = pd.concat([x for _, x, _ in out], ignore_index=True)
    us = np.concatenate([[u] * len(x) for u, x, _ in out])
    ui = np.concatenate([i for _, _, i in out])
    for c in F:
        V[c] = V[c].astype(float) if c in num else V[c].astype(str)
    fe = lambda Q: pd.DataFrame(
        {
            **{
                c: (
                    Q[c].astype(float)
                    if c in num
                    else pd.Categorical(
                        Q[c].astype(str), categories=sorted(set(D[c].astype(str)) | set(V[c]))
                    ).codes
                )
                for c in F
            },
            **{c + '_dig': ((Q[c].astype(float).abs() * 1e6).round() % 1000) for c in num},
        }
    )
    for u in REL[t]:
        W = V[us == u]
        X = pd.concat([fe(D), fe(W)], ignore_index=True)
        y = np.r_[np.ones(len(D)), np.zeros(len(W))]
        r = []
        for cols in (F, list(X)):
            p = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
                p[b] = (
                    lgb.LGBMClassifier(
                        n_estimators=150,
                        learning_rate=0.03,
                        num_leaves=15,
                        min_child_samples=20,
                        colsample_bytree=0.6,
                        subsample=0.7,
                        subsample_freq=1,
                        verbose=-1,
                        n_jobs=2,
                    )
                    .fit(X[cols].iloc[a], y[a])
                    .predict_proba(X[cols].iloc[b])[:, 1]
                )
            r.append(round(ra(y, p), 3))
        lv = {c: round(1 - W[c].isin(set(D[c].astype(str))).mean(), 3) for c in cat}
        print(
            f'{t}: {len(W)} new rows from {u}; own against new rows AUC {r[0]} (with last digits {r[1]}); found share {keep[u]:.3f}; unknown labels',
            {k: v for k, v in lv.items() if v > 0},
            flush=True,
        )
    return t, dict(rows=V, u=us, ui=ui, keep=keep)


_V = None


def extra(t, k, n):
    """n extra rows of split k (row numbers of the table of t's extra rows), and which of them stay findable in their source"""
    global _V
    if _V is None:
        _V = pd.read_pickle(next(f for f in ('out/vrows.pkl', 'vrows.pkl') if os.path.exists(f)))
    if t not in _V:
        return None
    v = _V[t]
    rs = np.random.RandomState(31337 + 1009 * k + int(t[1:]))
    i = np.sort(rs.permutation(len(v['rows']))[:n])
    return v, i, rs.rand(len(i)) < np.array([v['keep'][a] for a in v['u'][i]])


if __name__ == '__main__':
    from joblib import Parallel, delayed

    pd.to_pickle(dict(Parallel(3)(delayed(build)(t) for t in REL)), 'out/vrows.pkl')
    print({t: len(v['rows']) for t, v in pd.read_pickle('out/vrows.pkl').items()})
