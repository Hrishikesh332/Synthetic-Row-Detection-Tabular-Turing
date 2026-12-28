"""Real rows of related tables written as rows of t (every column of t must be mapped), pooled with t's own real rows: one population, many more independent rows.
python poolrows.py T36,T23,..  -> out/pool/{t}.pkl  dict(own, plus=[(u, rows, link to own row or -1)], test=[(u, rows, row_id)])   and a classifier check own against translated rows"""

import sys
from rfam import *

SIBS = {'T36': ['T23'], 'T23': ['T36'], 'T13': ['T16'], 'T03': ['T16']}


def fmap(t, u):
    f1, f2 = f'out/rfam/{t}_{u}.pkl', f'out/rfam/{u}_{t}.pkl'
    f1 = f1 if os.path.exists(f1) or os.path.exists(f2) else f'out/rfam_use/{t}_{u}.pkl'
    f2 = f2 if os.path.exists(f1) or os.path.exists(f2) else f'out/rfam_use/{u}_{t}.pkl'
    fwd = os.path.exists(f1)
    return pd.read_pickle(f1 if fwd else f2), fwd


def refine_digits(v, cell, own, rs):
    """digits that u does not have: with the probability that a real value repeats an own value (own halves) one of the own values inside the coarse cell, otherwise a uniform draw"""
    h = rs.rand(len(own)) < 0.5
    ps = np.isin(own[h], own[~h]).mean()
    s = np.sort(own)
    lo, hi = np.searchsorted(s, v - cell / 2 - 1e-6, 'left'), np.searchsorted(s, v + cell / 2 + 1e-6, 'right')
    f = np.isfinite(v)
    out = np.full(len(v), np.nan)
    h = f & (hi > lo) & (rs.rand(len(v)) < ps)
    out[h] = s[lo[h] + (rs.rand(h.sum()) * (hi[h] - lo[h])).astype(int)]
    q = f & ~h
    out[q] = np.round(v[q] + (rs.rand(q.sum()) - 0.5) * (cell - 1))
    return out


def translate(t, u):
    M, fwd = fmap(t, u)
    DT, KT, nt, ct = tab(t)
    tr, te, Fu, nu, cu = load(u)
    DU = tr[tr.label == 'real'][Fu].reset_index(drop=True)
    GU = table_grids(u)
    rs = np.random.RandomState(5)
    O = {}
    info = []
    for nm, Q in (('rows', DU), ('test', te[Fu].reset_index(drop=True))):
        o = pd.DataFrame(index=range(len(Q)))
        for a, b, fa, fb, d, sh, ch in M['num']:
            p, q = (a, b) if fwd else (b, a)
            x = Q[q].values.astype(float)
            kt, g, st = KT[p]
            if fa == 'aff':
                r, c = fb
                v = x * r + c if fwd else (x - c) / r
                if st:
                    k = np.round((v - g) / st)
                    v = np.where(np.abs(k * st + g - v) < 0.3 * st, k * st + g, v)
                else:
                    s = np.unique(kt[np.isfinite(kt)])
                    i = np.searchsorted(s, np.nan_to_num(v)).clip(1, len(s) - 1)
                    i = np.where(np.abs(s[i] - v) < np.abs(s[i - 1] - v), i, i - 1)
                    v = np.where(np.abs(s[i] - v) < 4e-6 * (1 + np.abs(v)), s[i], v)
                o[p] = np.round(v, 6)
            else:
                h0, s0 = [float(z) for z in GU[q][:2]]
                k = np.round((x - h0) / s0)
                Fa, Fb, D = (fa, fb, d) if fwd else (fb, fa, -d)
                v = (k * Fb + D) / Fa
                own = kt[np.isfinite(kt)]
                o[p] = np.round(
                    g
                    + st
                    * (
                        tie(v, pd.Series(own).value_counts().to_dict())
                        if Fa >= Fb
                        else refine_digits(v, Fb / Fa, own, rs)
                    ),
                    6,
                )
        for a, b, m, sh, ch in M['cat']:
            p, q = (a, b) if fwd else (b, a)
            m = m if 'dir' in m else {'dir': 'w2v', 'map': m}
            to_t = (m['dir'] == 'w2v') == fwd
            mp = m['map']
            w = Q[q].astype(str)
            if to_t:
                z = w.map(mp).values.astype(object)
            else:
                fr = DT[p].astype(str).value_counts()
                inv = {}
                for x, y in mp.items():
                    inv.setdefault(y, []).append(x)
                z = np.array([None] * len(w), object)
                for y, xs in inv.items():
                    i = np.where(w.values == y)[0]
                    pr = np.array([fr.get(x, 0) + 0.5 for x in xs], float)
                    z[i] = np.array(xs, object)[rs.choice(len(xs), len(i), p=pr / pr.sum())]
            o[p] = z
        amb = {}
        for a_, b_, m, sh, ch in M['cat']:
            p, q = (a_, b_) if fwd else (b_, a_)
            m = m if 'dir' in m else {'dir': 'w2v', 'map': m}
            if (m['dir'] == 'w2v') != fwd and len(set(m['map'].values())) < len(m['map']):
                amb[p] = (q, m['map'])
        if amb:
            P = list(amb)
            own = pd.DataFrame({p: DT[p].astype(str).map(amb[p][1]) for p in P})
            new = pd.DataFrame({p: Q[amb[p][0]].astype(str).values for p in P})
            oth = [c for c in o if c not in P]
            key = lambda D: pd.Series(['|'.join(z_) for z_ in D.values.astype(str)])
            ko, kn = key(own), key(new)
            ix = {k_: np.where(ko.values == k_)[0] for k_ in kn.unique()}
            rk = lambda c, x: np.searchsorted(
                np.sort(DT[c].astype(float).values), np.nan_to_num(np.asarray(x, float))
            ) / len(DT)
            So = {c: (rk(c, DT[c]) if c in nt else DT[c].astype(str).values) for c in oth}
            Sn = {c: (rk(c, o[c]) if c in nt else o[c].astype(str).values) for c in oth}
            for i, k_ in enumerate(kn):
                J_ = ix[k_]
                if len(J_) == 0:
                    continue
                sc = sum(
                    (
                        1.5 * (So[c][J_] == Sn[c][i])
                        if c not in nt
                        else 1.5 * np.exp(-np.abs(So[c][J_] - Sn[c][i]) / 0.08)
                    )
                    for c in oth
                )
                w_ = np.exp(sc - sc.max())
                h = J_[rs.choice(len(J_), p=w_ / w_.sum())]
                for p in P:
                    o.at[i, p] = str(DT[p].iloc[h])
        O[nm] = o
    miss = [c for c in nt + ct if c not in O['rows']]
    I, J = (M['I'], M['J']) if fwd else (M['J'], M['I'])
    link = np.full(len(DU), -1)
    link[J] = I
    if not miss:
        O = {k: v[list(DT.columns)] for k, v in O.items()}
    return (
        O,
        miss,
        link,
        te.row_id.values,
        [(p, round(O['rows'][p].isna().mean(), 3)) for p in O['rows'] if O['rows'][p].isna().any()],
    )


if __name__ == '__main__':
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score as ra

    os.makedirs('out/pool', exist_ok=True)
    for t in sys.argv[1].split(','):
        DT, KT, nt, ct = tab(t)
        P = dict(own=DT, plus=[], test=[])
        for u in SIBS[t]:
            O, miss, link, rid, na = translate(t, u)
            print(
                f'== {t} <- {u}: {len(O["rows"])} rows, linked to own rows {(link>=0).sum()}, columns without a map {miss}, unmapped cells {na}'
            )
            if miss:
                continue
            ok = O['rows'].notna().all(axis=1).values
            okt = O['test'].notna().all(axis=1).values
            P['plus'].append((u, O['rows'][ok].reset_index(drop=True), link[ok]))
            P['test'].append((u, O['test'][okt].reset_index(drop=True), rid[okt]))
            Z = O['rows'][ok & (link < 0)]
            R = DT
            fe = lambda D: pd.DataFrame(
                {
                    **{
                        c: (
                            D[c].astype(float)
                            if c in nt
                            else pd.Categorical(
                                D[c].astype(str),
                                categories=sorted(set(R[c].astype(str)) | set(Z[c].astype(str))),
                            ).codes
                        )
                        for c in DT.columns
                    },
                    **{c + '_dig': ((D[c].astype(float).abs() * 1e6).round() % 1000) for c in nt},
                    **{
                        c
                        + '_seen': D[c]
                        .astype(float)
                        .round(6)
                        .isin(set(R[c].astype(float).round(6)))
                        .astype(float)
                        for c in nt
                    },
                }
            )
            X = pd.concat([fe(R), fe(Z)], ignore_index=True)
            y = np.r_[np.ones(len(R)), np.zeros(len(Z))]
            r = []
            for nm, cols in (
                ('values', list(DT.columns)),
                ('values and last digits', [c for c in X if not c.endswith('_seen')]),
            ):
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
                r.append(f'{nm} {ra(y,p):.3f}')
            h = np.random.RandomState(0).rand(len(R)) < 0.5
            seen = {
                c: (
                    round(
                        float(Z[c].astype(float).round(6).isin(set(R[c].astype(float).round(6))).mean()), 2
                    ),
                    round(
                        float(
                            R[c][h].astype(float).round(6).isin(set(R[c][~h].astype(float).round(6))).mean()
                        ),
                        2,
                    ),
                )
                for c in nt
            }
            print(
                '   own against translated rows (.5 = same population):',
                ' | '.join(r),
                '| share of values seen among own rows (translated, own halves)',
                seen,
            )
        n = len(DT) + sum((l < 0).sum() for _, _, l in P['plus'])
        print(f'{t}: own {len(DT)} rows, pooled about {n}')
        pd.to_pickle(P, f'out/pool/{t}.pkl')
