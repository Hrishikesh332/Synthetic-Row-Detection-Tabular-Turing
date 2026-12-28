"""Real rows of a sibling table u written in the columns, units and labels of table t.
Numeric: affine map from the quantile functions, made exact when both columns live on the same raw grid. Categorical: one-to-one relabelling that makes frequencies and the dependence on the other matched columns agree (Hungarian, iterated, restarts).
python sibmap.py t-u,...   -> validation: classifier between own and mapped rows (AUC .5 = same population), out/sibmap/{t}_{u}.pkl"""

import sys
from common_i import *
from scipy.optimize import linear_sum_assignment as lsa
from joblib import Parallel, delayed
from tabturing.copies.grids import table_grids


def nummap(x, y, gx=None, gy=None):
    """x values of t, y values of u -> r, c with t = r*u + c"""
    g = np.linspace(0.04, 0.96, 93)
    qx, qy = np.quantile(x, g), np.quantile(y, g)
    w = 1 / np.maximum(np.gradient(qy), np.ptp(qy) / 200)
    r, c = np.polyfit(qy, qx, 1, w=np.sqrt(w)) if np.ptp(qy) > 1e-9 else (1.0, 0.0)
    ex = 0
    if gx is not None and gy is not None:
        k = float(gx[1]) / float(gy[1])
        if abs(np.log(k / r)) < 0.12:
            r_ = k
            sx = float(gx[1])
            c0 = np.median(qx - r_ * qy)
            z = r_ * y
            fx = pd.Series(np.round((x - float(gx[0])) / sx).astype(np.int64)).value_counts(normalize=True)
            best = []
            for m in range(-60, 61):
                off = np.round((c0 + r_ * float(gy[0]) - float(gx[0])) / sx) + m
                cc = float(gx[0]) + off * sx - r_ * float(gy[0])
                kk = np.round((z + cc - float(gx[0])) / sx).astype(np.int64)
                p = pd.Series(kk).map(fx).fillna(0).values
                dq = np.abs(np.quantile(z + cc, g) - qx).mean()
                best.append((np.log(p + 0.05 / len(x)).mean() - dq * 3, m, cc))
            best.sort(reverse=True)
            r, c, ex = r_, best[0][2], best[0][0] - np.median([b[0] for b in best[1:15]])
    return r, c, ex


def labelmap(t, u, R, S, pn, pc, rounds=12, starts=8, seed=0):
    """categorical relabelling u -> t for the matched pairs pc, using numeric ranks of pn"""
    rs = np.random.RandomState(seed)
    nt, nu = len(R), len(S)
    lt = {a: list(R[a].value_counts().index) for a, b in pc}
    lu = {b: list(S[b].value_counts().index) for a, b in pc}
    OT = {a: np.stack([(R[a] == l).values for l in lt[a]], 1).astype(np.float32) for a, b in pc}
    OU = {b: np.stack([(S[b] == l).values for l in lu[b]], 1).astype(np.float32) for a, b in pc}
    KT = {a: np.digitize(R[a].values, np.quantile(R[a].dropna(), np.linspace(0.1, 0.9, 9))) for a, b in pn}
    KU = {}
    for a, b in pn:
        KU[b] = np.digitize(S[b].values, np.quantile(S[b].dropna(), np.linspace(0.1, 0.9, 9)))
    E = lambda k: np.eye(10, dtype=np.float32)[k]
    base = {}
    for a, b in pc:
        nA, nB = OT[a].sum(0), OU[b].sum(0)
        fa, fb = nA / nt, nB / nu
        C = (fa[:, None] - fb[None]) ** 2 / (
            (fa[:, None] * (1 - fa[:, None])) / nt + (fb * (1 - fb))[None] / nu + 1e-7
        )
        for x, y in pn:
            PA, PB = (OT[a].T @ E(KT[x]) + 0.5) / (nA[:, None] + 5), (OU[b].T @ E(KU[y]) + 0.5) / (
                nB[:, None] + 5
            )
            V = PA[:, None] * (1 - PA[:, None]) / (nA[:, None, None] + 1) + PB[None] * (1 - PB[None]) / (
                nB[None, :, None] + 1
            )
            C = C + ((PA[:, None] - PB[None]) ** 2 / V).sum(2) * 0.9
        base[a] = C
    CT = {(a, x): (OT[a].T @ OT[x]) for a, _ in pc for x, _ in pc if x != a}
    CU = {(b, y): (OU[b].T @ OU[y]) for _, b in pc for _, y in pc if y != b}
    best = None

    def rare(a, b, C):
        C = C.copy()
        i = [k for k, l in enumerate(lt[a]) if 'RARE' in l]
        j = [k for k, l in enumerate(lu[b]) if 'RARE' in l]
        for x in i:
            C[x] += 1e4
        for y in j:
            C[:, y] += 1e4
        for x in i:
            for y in j:
                C[x, y] -= 2e4
        return C

    for s in range(starts):
        M = {}
        for a, b in pc:
            C = rare(a, b, base[a])
            C = C * (1 if s == 0 else np.exp(rs.normal(0, 0.5, C.shape)))
            M[a] = dict(zip(*lsa(C)))
        for it in range(rounds):
            ch = 0
            tot = 0
            for a, b in pc:
                C = base[a].copy()
                nA, nB = OT[a].sum(0), OU[b].sum(0)
                for x, y in pc:
                    if x == a:
                        continue
                    i, j = np.array(list(M[x].keys())), np.array(list(M[x].values()))
                    PA = np.column_stack([CT[a, x][:, i], nA - CT[a, x][:, i].sum(1)]) / np.maximum(
                        nA[:, None], 1
                    )
                    PB = np.column_stack([CU[b, y][:, j], nB - CU[b, y][:, j].sum(1)]) / np.maximum(
                        nB[:, None], 1
                    )
                    V = (PA + 0.3 / (nA[:, None] + 1))[:, None] / (nA[:, None, None] + 1) + (
                        PB + 0.3 / (nB[:, None] + 1)
                    )[None] / (nB[None, :, None] + 1)
                    C = C + ((PA[:, None] - PB[None]) ** 2 / V).sum(2)
                C = rare(a, b, C)
                i, j = lsa(C)
                m = dict(zip(i, j))
                ch += m != M[a]
                M[a] = m
                tot += C[i, j].sum() / len(i)
            if not ch:
                break
        if best is None or tot < best[0] - 1e-6:
            best = (tot, {a: dict(M[a]) for a, _ in pc})
    return {(a, b): {lu[b][j]: lt[a][i] for i, j in best[1][a].items()} for a, b in pc}, best[0]


def mapped(t, u, pairs, rows=None):
    """rows of u (default: its released real rows) in the space of t, columns without partner missing"""
    A_, _, F, num, cat = load(t)
    B_, _, F2, n2, c2 = load(u)
    R, S = A_[A_.label == 'real'].reset_index(drop=True), B_[B_.label == 'real'].reset_index(drop=True)
    G1, G2 = table_grids(t), table_grids(u)
    pn = [(a, b) for a, b in pairs if a in num]
    pc = [(a, b) for a, b in pairs if a in cat]
    N = {(a, b): nummap(R[a].dropna().values, S[b].dropna().values, G1.get(a), G2.get(b)) for a, b in pn}
    L, cost = labelmap(t, u, R, S, pn, pc) if pc else ({}, 0)
    Q = S if rows is None else rows
    O = pd.DataFrame(index=range(len(Q)))
    for a in F:
        b = next((y for x, y in pairs if x == a), None)
        if b is None:
            O[a] = np.nan if a in num else None
        elif a in num:
            r, c, _ = N[a, b]
            O[a] = Q[b].values * r + c
        else:
            O[a] = Q[b].map(L[a, b]).fillna('L_OTHER').values
    return O[F], R[F], N, L, cost


def c2st(R, O, cols, num, seed=0, n=4000):
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    m = min(n, len(R))
    q = min(n, len(O))
    X = pd.concat(
        [R[cols].sample(m, random_state=seed), O[cols].sample(q, random_state=seed)], ignore_index=True
    )
    y = np.r_[np.ones(m), np.zeros(q)]
    for c in cols:
        if c not in num:
            X[c] = pd.factorize(X[c].astype(str))[0]
        else:
            X[c] = X[c].round(2)
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(X, y):
        p[b] = (
            lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=30,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                verbose=-1,
                n_jobs=1,
            )
            .fit(X.iloc[a], y[a])
            .predict_proba(X.iloc[b])[:, 1]
        )
    au = [roc_auc_score(y, X[c]) for c in cols if c in num]
    return roc_auc_score(y, p), max([abs(a - 0.5) for a in au], default=0)


def run(t, u, pairs=None):
    if pairs is None:
        O = pd.read_pickle('out/sib.pkl')[0]
        x = O.get((t, u)) or O.get((u, t))
        pairs = [(a, b) if (t, u) in O else (b, a) for a, b, *_ in x['pairs']]
    num = load(t)[3]
    O_, R, N, L, cost = mapped(t, u, pairs)
    cols = [a for a, b in pairs]
    r = c2st(R, O_, cols, num)
    os.makedirs('out/sibmap', exist_ok=True)
    pd.to_pickle(dict(pairs=pairs, rows=O_, num=N, lab=L, auc=r[0]), f'out/sibmap/{t}_{u}.pkl')
    one = [(a, c2st(R, O_, [a], num)[0]) for a in cols]
    return (
        f"{t} <- {u}: {len(cols)} columns, own rows {len(R)}, sibling rows {len(O_)}, joint AUC {r[0]:.3f} | single columns "
        + ' '.join(f'{a}:{v:.2f}' for a, v in one)
        + ' | exact grids '
        + ' '.join(f'{a}:{r_:.4f}({e:.1f})' for (a, b), (r_, c, e) in N.items())
        + f' | label cost {cost:.1f}'
    )


if __name__ == '__main__':
    P = [p.split('-') for p in sys.argv[1].split(',')]
    for s in Parallel(3)(delayed(run)(t, u) for t, u in P):
        print(s, flush=True)
