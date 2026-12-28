"""G2 glues two donor rows at one fixed column split per table: round(0.4 d) columns come from one donor, the rest
from the other. The split is recovered from the unlabelled test rows alone.

search  exact twins (test rows that reuse a donor agree on one block and nowhere else) plus a composite-likelihood
        mixture whose background is the copies of the other eight generators; local swap search from many seeds.
vote    the best candidates compete as classes of the full in-table classifier over five rounds, with swap moves
        around the leaders.
The G2 copy then samples splits in proportion to their vote score, because trusting one wrong split hurts.

    python -m tabturing.copies.g2_split search
    python -m tabturing.copies.g2_split vote
"""

import sys
from collections import Counter
from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import G2_SPLITS, N_JOBS, TABLES, atomic_pickle, by_size, finish, out_of_time
from ..data import load, real_parts
from ..features import build, copy_matrix
from .grids import round_to_grid, table_grids
from .rows import read_rows

SEARCH_BACKGROUND = [
    "G1_c2",
    "G3_tv300",
    "G4_n20",
    "G4_n7",
    "G5_raw",
    "G6_dd8k",
    "G7_arff",
    "G8_bw3",
    "G9_q100",
]
VOTE_BACKGROUND = ["G1_c2", "G3_tv300", "G4_n20", "G5_raw", "G6_dd8k", "G7_t100", "G8_bw5", "G9_q100"]
SPLITS = ("0", "0f", "1", "1f")


class PairModel:
    """Pairwise dependence of a table's real rows and a learned score of how strongly a row breaks it.

    Columns are discretised (6 and 14 bins); a column pair is kept if its PMI map is informative on held-out rows.
    The weight of each pair is learned on real rows glued at random splits (maps on one half, weights on the other).
    """

    def __init__(self, table, thr=0.04, bins=(6, 14), seed=0):
        self.table = table
        self.train, self.test, self.feats, self.num, self.cat = load(table)
        _, self.R, self.H = real_parts(table)
        self.d = len(self.feats)
        self.bins = bins
        rs = np.random.RandomState(seed)
        self.half = rs.rand(len(self.R)) < 0.5
        self.maps_half = self._pmi_maps(self.R[~self.half])
        self.maps_full = self._pmi_maps(self.R)
        X2 = self.R[self.half]
        keys = []
        for b, B in enumerate(bins):
            d2 = self._discretise(X2, B)
            perm = rs.permutation(len(d2))
            for (i, j), pmi in self.maps_half[b].items():
                gain = pmi[d2[:, i], d2[:, j]].mean() - pmi[d2[:, i], d2[perm, j]].mean()
                if gain > thr:
                    keys.append((b, i, j))
        self.keys = np.array(keys)
        self.w = self._fit_weights(rs)

    def _discretise(self, D, B):
        out = np.zeros((len(D), self.d), int)
        for j, c in enumerate(self.feats):
            if c in self.num:
                q = np.unique(np.quantile(self.R[c], np.linspace(0, 1, B + 1)[1:-1]))
                out[:, j] = np.searchsorted(q, D[c].values, "right")
            else:
                top = self.R[c].value_counts().index[: B + 6]
                index = {v: i for i, v in enumerate(top)}
                out[:, j] = D[c].map(index).fillna(B + 6).astype(int)
        return out

    def _pmi_maps(self, Rm):
        out = []
        for B in self.bins:
            dR = self._discretise(Rm, B)
            maps = {}
            for i in range(self.d):
                for j in range(i + 1, self.d):
                    J = np.zeros((B + 8, B + 8))
                    np.add.at(J, (dR[:, i], dR[:, j]), 1)
                    N = len(dR)
                    E = J.sum(1, keepdims=True) * J.sum(0, keepdims=True) / N / N
                    a = 4.0 if B > 8 else 2.0
                    P = (J + a * E) / (N + a)
                    maps[i, j] = np.clip(np.log((P + 1e-9) / (E + 1e-9)), -4, 4)
            out.append(maps)
        return out

    def values(self, D, maps):
        """PMI of every kept column pair for the rows of D."""
        if not len(self.keys):
            return np.zeros((len(D), 0))
        disc = [self._discretise(D, B) for B in self.bins]
        return np.column_stack([maps[b][i, j][disc[b][:, i], disc[b][:, j]] for b, i, j in self.keys])

    def _fit_weights(self, rs, reps=12):
        X2 = self.R[self.half].reset_index(drop=True)
        n = len(X2)
        V, y = [], []
        for _ in range(reps):
            S = rs.rand(self.d) < rs.uniform(0.25, 0.5)
            if S.all() or not S.any():
                continue
            perm = rs.permutation(n)
            G = X2.copy()
            for j in np.where(S)[0]:
                G[self.feats[j]] = X2[self.feats[j]].values[perm]
            crossed = S[self.keys[:, 1]] != S[self.keys[:, 2]]
            for D, label in ((X2, 0), (G, 1)):
                V.append(-self.values(D, self.maps_half) * crossed)
                y.append(np.full(n, label))
        V, y = np.vstack(V), np.concatenate(y)
        k = V.shape[1]

        def loss(p):
            w = p[:k]
            z = V @ w + p[k]
            pr = 1 / (1 + np.exp(-z))
            nll = np.logaddexp(0, z).mean() - (y * z).mean() + 2e-3 * (w**2).sum() + 5e-4 * np.abs(w).sum()
            grad = np.r_[V.T @ (pr - y) / len(y) + 4e-3 * w + 5e-4, (pr - y).mean()]
            return nll, grad

        bounds = [(0, 1)] * k + [(-5, 5)]
        return minimize(loss, np.r_[np.full(k, 0.1), 0], jac=True, bounds=bounds, method="L-BFGS-B").x[:k]

    def break_scores(self, D):
        return -self.values(D, self.maps_full) * self.w


def composite_objective(T, A, BG, pi_s=0.026, pi_syn=0.23):
    """Log-likelihood gain of explaining the test rows with a G2 class glued at split S, against a background of
    real rows and the other generators (BG: log-likelihood ratios to real)."""
    ks = T.keys[:, 1:]
    M = BG.shape[1] - 1
    bgl = logsumexp(
        np.column_stack([BG[:, 0] + np.log(1 - pi_syn), BG[:, 1:] + np.log((pi_syn - pi_s) / M)]), axis=1
    )

    def f(S):
        crossed = S[ks[:, 0]] != S[ks[:, 1]]
        ll = (A[:, crossed].sum(1) if crossed.any() else np.full(len(A), -50.0)) + np.log(pi_s)
        return (np.logaddexp(bgl, ll) - bgl).sum()

    return f


def background_model(T, C=0.05):
    """Multinomial logistic model of log p_m(x) / p_real(x) for the copies of the other generators."""
    X = [T.values(T.R[T.half], T.maps_half)]
    y = [0] * len(X[0])
    for k, m in enumerate(SEARCH_BACKGROUND, 1):
        D = pd.concat([read_rows(T.table, m, s, 0, T.cat) for s in ("0", "0f")], ignore_index=True)
        for c in T.cat:
            D[c] = D[c].astype(str)
        D = D.sample(min(700, len(D)), random_state=0)
        X.append(T.values(D, T.maps_half))
        y += [k] * len(D)
    X, y = np.vstack(X), np.array(y)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=500).fit(scaler.transform(X), y)
    prior = np.log(np.bincount(y) / len(y))

    def log_ratio(D):
        L = lr.decision_function(scaler.transform(T.values(D, T.maps_full))) - prior
        return L - L[:, :1]

    return log_ratio


def rare_agreements(D, ref, max_freq=0.004, cap=40):
    """Pairs of rows of D that share a rare value: which columns agree exactly, and the surprise of each agreement."""
    V = D.values
    n, d = V.shape
    surprise = np.zeros((n, d))
    pairs = Counter()
    both = pd.concat([D, ref], ignore_index=True)
    for j, c in enumerate(D.columns):
        freq = both[c].value_counts(normalize=True)
        x = D[c].map(freq).values.astype(float)
        surprise[:, j] = -np.log(x)
        count = D[c].map(D[c].value_counts()).values
        w = np.where((x <= max(max_freq, 3 / len(both))) & (count >= 2) & (count <= cap))[0]
        for _, ix in D.iloc[w].groupby(c).indices.items():
            for a, b in combinations(sorted(w[ix]), 2):
                pairs[a, b] += 1
    P = np.array(list(pairs))
    if not len(P):
        return np.zeros((0, d), bool), np.zeros((0, d))
    E = V[P[:, 0]] == V[P[:, 1]]
    return E, surprise[P[:, 0]] * E


class TwinScore:
    """Poisson evidence that test rows agree exactly on block S (and on its complement) more often than chance."""

    def __init__(self, T):
        test = T.test[T.feats].reset_index(drop=True)
        real = T.train[T.train.label == "real"][T.feats].reset_index(drop=True)
        self.E, self.U = rare_agreements(test, real)
        self.Er, self.Ur = rare_agreements(real, test)
        self.scale = (0.77 * len(test) / len(real)) ** 2
        self.lam = (0.026 * len(test)) ** 2 / 2 / (0.45 * len(real))
        self.log_pairs = np.log(len(test) ** 2 / 2)

    def _count(self, E, U, B):
        if not len(E):
            return 0
        agree = E[:, B].all(1)
        return int((agree & (U[:, ~B].sum(1) <= 4) & (U[:, B].sum(1) > self.log_pairs - 1)).sum())

    def _side(self, B):
        n = self._count(self.E, self.U, B)
        if n == 0:
            return 0.0
        inside, outside = np.where(B)[0], np.where(~B)[0]
        near = []
        for a in inside:
            for b in outside[:: max(1, len(outside) // 3)]:
                B2 = B.copy()
                B2[a], B2[b] = False, True
                near.append(self._count(self.E, self.U, B2))
        mu = self.scale * self._count(self.Er, self.Ur, B) + np.median(near) + 0.15
        n = min(n, 12)
        return max(0.0, n * np.log((mu + self.lam) / mu) - self.lam)

    def __call__(self, S):
        return self._side(S) + self._side(~S)


def search(table, n_init=25):
    """Best splits of size round(0.4 d) by local swap search on composite likelihood + 1.5 x twin evidence."""
    T = PairModel(table)
    f = composite_objective(T, T.break_scores(T.test), background_model(T)(T.test))
    twins = TwinScore(T)
    d = T.d
    k = int(round(0.4 * d))
    rs = np.random.RandomState(0)
    patterns = Counter()
    if len(twins.E):
        for E in twins.E[(twins.U.sum(1) > twins.log_pairs)]:
            if k - 1 <= int(E.sum()) <= d - 2:
                patterns[tuple(E)] += 1
    candidates = set()
    for e, _ in patterns.most_common(60):
        e = np.array(e)
        for s in (e, ~e):
            inside, outside = np.where(s)[0], np.where(~s)[0]
            for _ in range(3):
                z = np.zeros(d, bool)
                chosen = list(rs.permutation(inside)[:k])
                chosen += list(rs.permutation(outside)[: k - len(chosen)])
                z[chosen] = True
                candidates.add(tuple(z))
    strong = [np.array(e) for e, _ in patterns.most_common(80)]
    for a in range(len(strong)):
        for b in range(a, len(strong)):
            x = strong[a] & strong[b]
            if x.sum() == k:
                candidates.add(tuple(x))
            if (~x).sum() == k:
                candidates.add(tuple(~x))
    seeds = [np.array(z) for z in sorted(candidates, key=lambda z: -twins(np.array(z)))[:12]]
    for _ in range(n_init):
        z = np.zeros(d, bool)
        z[rs.choice(d, k, replace=False)] = True
        seeds.append(z)
    results = {}
    for S in seeds:
        S = S.copy()
        current = f(S) + 1.5 * twins(S)
        while True:
            best = (current, None)
            for a in np.where(S)[0]:
                for b in np.where(~S)[0]:
                    S[a], S[b] = False, True
                    v = f(S)
                    v = v + 1.5 * twins(S) if v + 45 > best[0] else -1e9
                    S[a], S[b] = True, False
                    if v > best[0] + 1e-6:
                        best = (v, (a, b))
            if best[1] is None:
                break
            a, b = best[1]
            S[a], S[b] = False, True
            current = best[0]
        results[tuple(S)] = (current, twins(S), f(S))
    return dict(table=table, feats=T.feats, k=k, top=sorted(results.items(), key=lambda x: -x[1][0])[:30])


def glue(A, feats, S, n, rs):
    """n rows glued from two random donors of A: columns in S from the first, the rest from the second."""
    a, b = rs.randint(0, len(A), n), rs.randint(0, len(A), n)
    return pd.DataFrame({c: np.where(S[j], A[c].values[a], A[c].values[b]) for j, c in enumerate(feats)})


def class_likelihood(table, candidates, split, n_per=450):
    """Each candidate split becomes a class of the in-table classifier next to the other copies; returns the
    log-likelihood gain of every candidate over the test rows at a fixed 2.56 % class share."""
    train, test, feats, num, cat = load(table)
    ab_seed, flip = int(split[0]), split.endswith("f")
    A, _, _ = real_parts(table, ab_seed, flip)
    rs = np.random.RandomState(5)
    grid = table_grids(table)
    E = [read_rows(table, m, split, 0, cat) for m in VOTE_BACKGROUND]
    for i, S in enumerate(candidates):
        x = round_to_grid(glue(A, feats, np.array(S), n_per, rs), num, cat, grid)[feats]
        x.insert(0, "row_id", [f"c{i}_{j}" for j in range(n_per)])
        x["label"] = f"zoo_S{i:02d}"
        E.append(x)
    E = pd.concat(E, ignore_index=True)
    for c in cat:
        E[c] = E[c].astype(str)
    info, meta, cell, cols = build(table, ab_seed=ab_seed, flip=flip, extra=E)
    X = copy_matrix(info, meta, cell, cols)
    part, lab = info.part.values, info.label.values
    train_rows = (part == "R") | (part == "X")
    classes = ["real"] + sorted(set(lab[part == "X"]))
    y = (
        pd.Series(np.where(part == "R", "real", lab)[train_rows])
        .map({c: i for i, c in enumerate(classes)})
        .values
    )
    w = 1.0 / np.bincount(y)[y]
    w /= w.mean()
    P = 0
    for s in (0, 1):
        model = lgb.LGBMClassifier(
            n_estimators=140,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.35,
            reg_lambda=4.0,
            random_state=s,
            verbose=-1,
            n_jobs=1,
        )
        P = P + model.fit(X[train_rows], y, sample_weight=w).predict_proba(X[part == "test"]) / 2
    L = np.clip(P / np.maximum(P[:, :1], 1e-4), 1e-3, 300)
    base = 0.77 + 0.0256 * L[:, [i for i, c in enumerate(classes) if c.startswith("zoo_G")]].sum(1)
    return [
        float(np.log(1 + 0.0256 * L[:, classes.index(f"zoo_S{i:02d}")] / base).sum())
        for i in range(len(candidates))
    ]


def vote(table, searched, n0=12, rounds=5):
    """Candidate splits compete as classifier classes; each round keeps the four leaders and proposes swaps."""
    T = PairModel(table)
    f = composite_objective(T, T.break_scores(T.test), background_model(T)(T.test))
    twins = TwinScore(T)
    d, k = T.d, searched["k"]
    rs = np.random.RandomState(2)
    prior = lambda S: (lambda a: 1.0 * twins(a) + 0.3 * f(a))(np.array(S))
    cands = [searched["top"][0][0]]
    for q in searched["top"][1:]:
        if len(cands) < n0 - 3 and min(np.sum(np.array(q[0]) != np.array(z)) for z in cands) >= 2:
            cands.append(q[0])
    patterns = (
        Counter(tuple(e) for e in twins.E[twins.U.sum(1) > twins.log_pairs + 3]) if len(twins.E) else {}
    )
    blocks = {
        z
        for e in patterns
        for z in ((e,) if sum(e) == k else ()) + ((tuple(not q for q in e),) if d - sum(e) == k else ())
    }
    for z in sorted(blocks, key=lambda z: -twins(np.array(z)))[:4]:
        if z not in cands:
            cands.append(z)
    while len(cands) < n0:
        z = np.zeros(d, bool)
        z[rs.choice(d, k, replace=False)] = True
        cands.append(tuple(z))
    scores = {}
    for r in range(rounds):
        for S, v in zip(cands, class_likelihood(table, cands, SPLITS[r % 4])):
            scores.setdefault(tuple(bool(q) for q in S), []).append(v)
        total = {S: np.mean(v) * (1 if len(v) > 1 else 0.9) + prior(S) for S, v in scores.items()}
        order = sorted(total, key=lambda S: -total[S])
        if r == rounds - 1:
            break
        cands = list(order[:4])
        seen = set(scores)
        tries = 0
        p = np.array([total[S] for S in order[:8]])
        p = np.exp((p - p.max()) / 5)
        W = sum(a * np.array(S, float) for a, S in zip(p, order)) / p.sum()
        while len(cands) < n0 and tries < 600:
            tries += 1
            z = np.array(order[0] if rs.rand() < 0.6 else order[rs.randint(min(3, len(order)))])
            inside, outside = np.where(z)[0], np.where(~z)[0]
            p_in, p_out = 1.1 - W[inside], W[outside] + 0.1
            m = 1 + (rs.rand() < 0.3)
            z[rs.choice(inside, m, replace=False, p=p_in / p_in.sum())] = False
            z[rs.choice(outside, m, replace=False, p=p_out / p_out.sum())] = True
            if tuple(bool(q) for q in z) not in seen:
                cands.append(tuple(z))
                seen.add(tuple(bool(q) for q in z))
    return [(S, total[S]) for S in order[:25]], T.feats


def vote_sampler(table, k=16, temp=3.0, n_random=0, seed=0):
    """G2 copy: k splits drawn from the vote's posterior (plus n_random random splits of the right size)."""
    ranked, feats = pd.read_pickle(G2_SPLITS / "vote.pkl")[table]
    v = np.array([x[1] for x in ranked])
    p = np.exp((v - v.max()) / temp)
    p /= p.sum()
    rs = np.random.RandomState(seed)
    d = len(feats)
    splits = [np.array(ranked[i][0]) for i in rs.choice(len(ranked), k - n_random, p=p)]
    for _ in range(n_random):
        z = np.zeros(d, bool)
        z[rs.choice(d, int(round(0.4 * d)), replace=False)] = True
        splits.append(z)

    def sample(A, num, cat, n, rs):
        out = [glue(A, feats, S, n // len(splits) + 1, rs) for S in splits]
        return pd.concat(out, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)[:n]

    return sample


def cached(step, table, *args):
    """Run search or vote for one table, cached on disk; False if the deadline has passed."""
    path = G2_SPLITS / step / f"{table}.pkl"
    if path.exists():
        return True
    if out_of_time():
        return False
    atomic_pickle((search if step == "search" else vote)(table, *args), path)
    print(table, "G2", step, flush=True)
    return True


if __name__ == "__main__":
    G2_SPLITS.mkdir(parents=True, exist_ok=True)
    step = sys.argv[1]
    if step == "search":
        finish(all(Parallel(n_jobs=N_JOBS)(delayed(cached)("search", t) for t in by_size(TABLES))))
        found = [pd.read_pickle(G2_SPLITS / "search" / f"{t}.pkl") for t in TABLES]
        pd.to_pickle({x["table"]: x for x in found}, G2_SPLITS / "search.pkl")
    elif step == "vote":
        searched = pd.read_pickle(G2_SPLITS / "search.pkl")
        finish(all(Parallel(n_jobs=N_JOBS)(delayed(cached)("vote", t, searched[t]) for t in by_size(TABLES))))
        voted = [pd.read_pickle(G2_SPLITS / "vote" / f"{t}.pkl") for t in TABLES]
        pd.to_pickle(dict(zip(TABLES, voted)), G2_SPLITS / "vote.pkl")
