"""In-table models of stage A, run on every table with all labelled rows known.

Detection: positive-unlabelled learning (reference rows against the pool), seeded by the cross-table detector and
refined by two rounds of cross-fitted soft self-training. Attribution: the cross-table generator posterior, balanced
per table, refines itself through a cross-fitted multi-class model on soft pseudo-labels. Tables with labelled rows
also get supervised detectors and attribution models per labelled generator, and an LDA adapted to the table.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from ..config import N_JOBS, REFERENCE, TABLES, atomic_pickle, by_size, finish, out_of_time
from ..features import in_table_matrix, load_saved
from .cross_table import RANGE_FEATS, load_meta
from .embedding import load_embedding

PI0 = 0.3
TEMPERATURE = 0.3
LGB_PU = dict(
    n_estimators=250,
    learning_rate=0.04,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=2.0,
)
LGB_REFINE = dict(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=15,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=3.0,
)
LGB_SUPERVISED = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=7,
    min_child_samples=5,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.3,
    reg_lambda=2.0,
)


def rank(x):
    return rankdata(x) / len(x)


def soft_labels(score, known_pos, known_neg, pi0=PI0):
    """Map within-table ranks to synthetic probabilities with a steep sigmoid around the assumed share."""
    w = 1 / (1 + np.exp(-(rank(score) - (1 - pi0)) / 0.06))
    w[known_pos] = 1.0
    w[known_neg] = 0.0
    return w


def load_table(table):
    info, meta, cell, cols = load_saved(table)
    return info, meta, in_table_matrix(info, meta, cell, cols)


def crossfit(X, is_ref, pool_w, seed, n_rep=2, K=5):
    """Out-of-fold scores of a classifier with reference rows as 0 and pool row i as 1 with weight pool_w[i]."""
    out = np.zeros(len(X))
    idx_ref, idx_pool = np.where(is_ref)[0], np.where(~is_ref)[0]
    for rep in range(n_rep):
        fold_ref = np.random.RandomState(seed + rep).randint(0, K, len(idx_ref))
        fold_pool = np.random.RandomState(seed + 100 + rep).randint(0, K, len(idx_pool))
        for k in range(K):
            tr_ref, tr_pool, w_pool = idx_ref[fold_ref != k], idx_pool[fold_pool != k], pool_w[fold_pool != k]
            X_tr = pd.concat([X.iloc[tr_ref], X.iloc[tr_pool], X.iloc[tr_pool]])
            y_tr = np.r_[np.zeros(len(tr_ref)), np.ones(len(tr_pool)), np.zeros(len(tr_pool))]
            w_tr = np.r_[np.ones(len(tr_ref)), w_pool, 1 - w_pool]
            keep = w_tr > 1e-4
            model = lgb.LGBMClassifier(**LGB_PU, random_state=seed + rep, verbose=-1, n_jobs=1)
            model.fit(X_tr[keep], y_tr[keep], sample_weight=w_tr[keep])
            test = np.r_[idx_ref[fold_ref == k], idx_pool[fold_pool == k]]
            out[test] += model.predict_proba(X.iloc[test])[:, 1] / n_rep
    return out


def supervised_detector(X, is_ref, pos_idx, score_idx, seeds=(0, 1, 2)):
    """Known rows of one generator against the reference rows."""
    idx_ref = np.where(is_ref)[0]
    out = np.zeros(len(score_idx))
    for s in seeds:
        rows = np.r_[idx_ref, pos_idx]
        y = np.r_[np.zeros(len(idx_ref)), np.ones(len(pos_idx))]
        w = np.r_[np.ones(len(idx_ref)), np.full(len(pos_idx), len(idx_ref) / max(1, len(pos_idx)) * 0.3)]
        model = lgb.LGBMClassifier(**LGB_SUPERVISED, random_state=s, verbose=-1, n_jobs=1)
        model.fit(X.iloc[rows], y, sample_weight=w)
        out += model.predict_proba(X.iloc[score_idx])[:, 1] / len(seeds)
    return out


def supervised_attribution(X, pos_idx, neg_idx, neg_w, score_idx, seeds=(0, 1, 2)):
    """Known rows of one generator against pool rows weighted by their synthetic probability."""
    out = np.zeros(len(score_idx))
    for s in seeds:
        rows = np.r_[pos_idx, neg_idx]
        y = np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))]
        w = np.r_[np.full(len(pos_idx), neg_w.sum() / max(1, len(pos_idx)) * 0.5), neg_w]
        model = lgb.LGBMClassifier(**LGB_SUPERVISED, random_state=s, verbose=-1, n_jobs=1)
        model.fit(X.iloc[rows], y, sample_weight=w)
        out += model.predict_proba(X.iloc[score_idx])[:, 1] / len(seeds)
    return out


def lda_space(Z, M):
    """Square-root mechanism mix among the synthetic zoo classes plus the range fingerprints."""
    zp = [c for c in Z.columns if c.startswith("zp_") and c != "zp_real"]
    P = Z[zp].clip(1e-4, 1).values
    mix = np.sqrt(P / P.sum(1, keepdims=True))
    return np.c_[mix, np.clip(np.nan_to_num(M[RANGE_FEATS].values.astype(float)), -8, 8)]


def lda_adapted(labelled, table, Xt, known_pos, known_gen, rep=4, shrink=0.9):
    """LDA on the labelled rows of all other tables plus this table's known rows, replicated `rep` times."""
    Xa, ya, ta = labelled
    other = ta != table
    X_tr = np.vstack([Xa[other]] + [Xt[known_pos]] * rep)
    y_tr = np.r_[ya[other], np.tile(known_gen, rep)]
    scaler = StandardScaler().fit(X_tr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink, priors=np.full(9, 1 / 9))
    lda.fit(scaler.transform(X_tr), y_tr)
    p = np.full((len(Xt), 9), 1e-6)
    p[:, lda.classes_] = lda.predict_proba(scaler.transform(Xt))
    return p


def sinkhorn(q, w, n_iter=10):
    """Balance soft assignments so that every generator gets the same synthetic mass (rows weighted by w)."""
    q = q.copy() + 1e-6
    for _ in range(n_iter):
        q = q / (w[:, None] * q).sum(0, keepdims=True)
        q = q / q.sum(1, keepdims=True)
    return q


def refine_attribution(X, is_ref, pool, w, q, known, seed, K=5, topk=3):
    """Cross-fitted 10-class model (0 = real, 1..9 = generators) on soft pseudo-labels.

    Reference rows are real; pool row i is real with weight 1 - w[i] and generator g with weight w[i] * q[i, g] for
    its top-3 generators. Rows with a known label are always in training with weight 3.
    """
    n_pool = len(pool)
    out = np.zeros((n_pool, 10))
    idx_ref = np.where(is_ref)[0]
    top = np.argsort(-q, 1)[:, :topk]
    fold = np.random.RandomState(seed).randint(0, K, n_pool)
    for k in range(K):
        tr = np.where(fold != k)[0]
        rows = [idx_ref, pool[tr]]
        ys = [np.zeros(len(idx_ref), int), np.zeros(len(tr), int)]
        ws = [np.ones(len(idx_ref)), 1 - w[tr]]
        for j in range(topk):
            g = top[tr, j]
            rows.append(pool[tr])
            ys.append(g + 1)
            ws.append(w[tr] * q[tr, g])
        if known:
            kp, kg = np.array(list(known.keys())), np.array(list(known.values()))
            rows.append(pool[kp])
            ys.append(kg + 1)
            ws.append(np.full(len(kp), 3.0))
        rows, ys, ws = np.concatenate(rows), np.concatenate(ys), np.concatenate(ws)
        keep = ws > 1e-3
        model = lgb.LGBMClassifier(
            **LGB_REFINE, objective="multiclass", random_state=seed, verbose=-1, n_jobs=1
        )
        model.fit(X.iloc[rows[keep]], ys[keep], sample_weight=ws[keep])
        test = np.where(fold == k)[0]
        p = np.full((len(test), 10), 1e-6)
        p[:, model.classes_] = model.predict_proba(X.iloc[pool[test]])
        out[test] += p
    return out


def table_run(table, det_glob, gen_glob, labelled):
    """Scores of every pool row of one table (test rows, labelled rows, held-out real rows)."""
    info, meta, X = load_table(table)
    part, lab = info.part.values, info.label.values
    is_ref = part == "R"
    pool = np.where(~is_ref)[0]
    rid = info.row_id.values[pool]
    pool_part, pool_lab = part[pool], lab[pool]
    dg = det_glob.reindex(rid).values
    qg = gen_glob.reindex(rid).values
    res = pd.DataFrame(dict(table=table, row_id=rid, part=pool_part, label=pool_lab))
    known_pos = np.where(pool_part == "L")[0]
    known_neg = np.where(pool_part == "H")[0]
    res["known"] = False
    res.loc[known_pos, "known"] = True
    res.loc[known_neg, "known"] = True

    target = np.ones(len(pool))
    target[known_neg] = 0.0
    pu = crossfit(X, is_ref, target, seed=1)[pool]
    s = 0.6 * rank(dg) + 0.4 * rank(pu)
    for it in range(2):
        st = crossfit(X, is_ref, soft_labels(s, known_pos, known_neg), seed=10 + it)[pool]
        s = 0.4 * rank(dg) + 0.2 * rank(pu) + 0.4 * rank(st)
    res["det_glob"], res["det_pu"], res["det_st"], res["det_uns"] = dg, pu, st, s

    w = soft_labels(s, known_pos, known_neg)
    q0 = qg / qg.sum(1, keepdims=True)
    qs = q0**TEMPERATURE
    qs = qs / qs.sum(1, keepdims=True)
    known = {int(kp): int(pool_lab[kp][1:]) - 1 for kp in known_pos}
    for kp, g in known.items():
        q0[kp] = np.eye(9)[g]
        qs[kp] = q0[kp]
    pr = refine_attribution(X, is_ref, pool, w, sinkhorn(qs, w), known, seed=3)
    q1 = pr[:, 1:] / pr[:, 1:].sum(1, keepdims=True)
    for g in range(9):
        res[f"q0_G{g + 1}"] = q0[:, g]
        res[f"q1_G{g + 1}"] = q1[:, g]
    if not len(known_pos):
        return res

    Z = load_embedding(table)
    assert (Z.row_id.values == rid).all()
    known_gen = np.array([int(x[1:]) - 1 for x in pool_lab[known_pos]])
    q_own = lda_adapted(labelled, table, lda_space(Z, meta.iloc[pool]), known_pos, known_gen)
    for g in range(9):
        res[f"qown_G{g + 1}"] = q_own[:, g]
    zc = [c for c in Z.columns if c.startswith("z")]
    Xz = pd.concat([X.iloc[pool].reset_index(drop=True), Z[zc].reset_index(drop=True)], axis=1)
    unknown = np.setdiff1d(np.arange(len(pool)), known_pos)
    fold = np.random.RandomState(5).randint(0, 4, len(pool))
    for g in sorted(set(pool_lab[known_pos])):
        pos = known_pos[pool_lab[known_pos] == g]
        others = known_pos[pool_lab[known_pos] != g]
        res[f"sup_{g}"] = supervised_detector(X, is_ref, pool[pos], pool)
        attr = np.zeros(len(pool))
        for k in range(4):
            neg = np.r_[unknown[fold[unknown] != k], others]
            neg_w = np.r_[w[unknown[fold[unknown] != k]] ** 2, np.ones(len(others))]
            test = np.where(fold == k)[0]
            attr[test] = supervised_attribution(Xz, pos, neg, neg_w, test, seeds=(0, 1))
        res[f"asupz_{g}"] = attr
    return res


if __name__ == "__main__":
    det_glob = pd.read_pickle(REFERENCE / "det_glob.pkl")
    gen_glob = pd.read_pickle(REFERENCE / "gen_glob.pkl")
    Z_all = pd.concat([load_embedding(t) for t in TABLES], ignore_index=True)
    I_all, M_all = load_meta()
    M_all.index = I_all.row_id.values
    L = (Z_all.part == "L").values
    labelled = (
        lda_space(Z_all[L], M_all.loc[Z_all.row_id[L].values]),
        Z_all.label[L].str[1:].astype(int).values - 1,
        Z_all.table[L].values,
    )

    def cached_run(t):
        path = REFERENCE / "in_table" / f"{t}.pkl"
        if path.exists():
            return True
        if out_of_time():
            return False
        atomic_pickle(table_run(t, det_glob, gen_glob, labelled), path)
        print(t, "in-table", flush=True)
        return True

    finish(all(Parallel(n_jobs=N_JOBS)(delayed(cached_run)(t) for t in by_size(TABLES))))
    out = [pd.read_pickle(REFERENCE / "in_table" / f"{t}.pkl") for t in TABLES]
    pd.concat(out, ignore_index=True).to_pickle(REFERENCE / "in_table.pkl")
