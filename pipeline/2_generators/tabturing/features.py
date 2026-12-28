"""Table-agnostic fingerprint features.

For a table, R are the reference real rows and U the pool: test rows, labelled synthetic rows L, held-out real rows H
and, optionally, extra rows X of our own generators. X rows are scored but never enter pool statistics. Every row gets
row-level meta features that are comparable across tables, and cell-level features for in-table models. Statistics
with respect to R or the pool always leave the row itself out, so reference rows and real pool rows stay exchangeable.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

from .config import FEATURES, atomic_pickle, out_of_time
from .data import dominant_lattice, load, real_parts

LGB_DEP = dict(
    n_estimators=120,
    learning_rate=0.08,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    n_jobs=1,
)
NUMERIC_ZERO_KEYS = [
    "logcR_z",
    "logcU_z",
    "off_exact_cnt",
    "off_exact_frac",
    "off_exact_any",
    "off_heap_z",
    "off_heap_frac",
    "off_heap_d",
    "off_all_frac",
    "n_exact",
    "n_heap",
    "oor_cnt",
    "oor_frac",
    "atmin_z",
    "atmin_cnt",
    "atmax_z",
    "atmax_cnt",
    "ext_mean",
    "ext_max",
    "tail0.01_z",
    "tail0.05_z",
    "mid_z",
    "zq_abs_mean",
    "zq_sq_mean",
    "raw_absmax",
]
CATEGORICAL_ZERO_KEYS = [
    "cat_lf_z",
    "cat_lf_min_z",
    "cat_llr_z",
    "cat_nov",
    "cat_rare_z",
    "combo_inR",
    "combo_logcR",
    "combo_inU",
    "pair_nov_z",
    "pair_nov_d",
    "pair_pmi_z",
    "pair_pmi_min",
]
UNSAFE_META = [
    "cat_lf_z",
    "cat_lf_min_z",
    "cat_llr_z",
    "combo_logcR",
    "pair_pmi_z",
    "pair_pmi_min",
    "logcR_z",
    "logcU_z",
]
POOL_META = (
    "novU",
    "inU",
    "dU",
    "logcU",
    "knn_fracU",
    "shareU",
    "bm_U",
    "combo_inU",
    "t_",
    "cat_llr",
    "bm_gap",
    "ncol",
)


def ecdf_rank(ref, x):
    """Mid-rank of x within the finite values of ref, in (0, 1)."""
    r = np.sort(ref[np.isfinite(ref)])
    if len(r) == 0:
        return np.full(len(x), 0.5)
    lo = np.searchsorted(r, x, "left")
    hi = np.searchsorted(r, x, "right")
    return (lo + hi + 1) / (2 * len(r) + 2)


def _zstat(ind, w, is_ref):
    """Row z-score of indicator hits over the columns w, against the leave-one-out rates of the reference rows."""
    n = len(ind)
    if w.sum() == 0:
        return np.zeros(n), np.zeros(n)
    p = ind[is_ref][:, w].mean(0)
    s = ind[:, w].sum(1)
    var = (p * (1 - p)).sum()
    return (s - p.sum()) / np.sqrt(var + 1e-3), ind[:, w].mean(1) - p.mean()


def _numeric(A, num, is_ref, is_pool, meta, cell):
    """Value reuse, lattice membership, range and tail statistics of the numeric cells."""
    n, m = len(A), len(num)
    in_ref, in_pool = np.zeros((n, m)), np.zeros((n, m))
    cnt_ref, cnt_pool = np.zeros((n, m)), np.zeros((n, m))
    on_lat = np.full((n, m), np.nan)
    p_ref = np.zeros(m)
    oor, at_min, at_max, uq = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
    kind = np.zeros(m, int)
    lat_kind = np.zeros(m, int)
    zq = np.zeros((n, m))
    for j, c in enumerate(num):
        v = A[c].values
        vr = v[is_ref]
        cR = pd.Series(v).map(pd.Series(vr).value_counts()).fillna(0).values - is_ref
        cU = pd.Series(v).map(pd.Series(v[is_pool]).value_counts()).fillna(0).values - is_pool
        cnt_ref[:, j], cnt_pool[:, j] = cR, cU
        in_ref[:, j], in_pool[:, j] = cR > 0, cU > 0
        p_ref[j] = in_ref[is_ref, j].mean()
        n_unique = pd.Series(vr).nunique()
        dl = dominant_lattice(vr)
        if dl is not None:
            a, s, cov = dl
            on_lat[:, j] = np.abs(v - (a + s * np.round((v - a) / s))) < 1.6e-6
            lat_kind[j] = 1 if cov >= 0.995 else 2
            cell[f"{c}__on"] = on_lat[:, j]
        kind[j] = 0 if n_unique < 60 else (1 if (dl is not None and dl[2] >= 0.995) else 2)
        lo, hi = vr.min(), vr.max()
        oor[:, j] = (v < lo - 1e-6) | (v > hi + 1e-6)
        at_min[:, j] = np.abs(v - lo) < 1e-6
        at_max[:, j] = np.abs(v - hi) < 1e-6
        u = ecdf_rank(vr, v)
        uq[:, j] = u
        zq[:, j] = norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
        cell[f"{c}"] = v
        cell[f"{c}__cR"] = np.log1p(cR)
        cell[f"{c}__cU"] = np.log1p(cU)

    if not m:
        for k in NUMERIC_ZERO_KEYS:
            meta[k] = np.zeros(n)
        return kind, zq, p_ref

    novel_shared = (1 - in_ref) * in_pool
    subsets = [
        ("all", np.ones(m, bool)),
        ("coarse", kind == 0),
        ("fine", kind == 1),
        ("cont", kind == 2),
        ("heap", lat_kind == 2),
        ("nolat", (lat_kind == 0) & (kind > 0)),
        ("dense", (kind > 0)),
    ]
    for name, w in subsets:
        meta[f"inR_z_{name}"], meta[f"inR_d_{name}"] = _zstat(in_ref, w, is_ref)
        meta[f"novU_z_{name}"], meta[f"novU_d_{name}"] = _zstat(novel_shared, w, is_ref)
        meta[f"inU_z_{name}"], meta[f"inU_d_{name}"] = _zstat(in_pool, w, is_ref)
        meta[f"ncol_{name}"] = np.full(n, w.sum())
    log_cnt = np.log1p(cnt_ref)
    dense = kind > 0
    if dense.any():
        mu, sd = log_cnt[is_ref][:, dense].mean(0), log_cnt[is_ref][:, dense].std(0) + 1e-6
        meta["logcR_z"] = ((log_cnt[:, dense] - mu) / sd).mean(1)
        log_cnt_u = np.log1p(cnt_pool)
        mu, sd = log_cnt_u[is_ref][:, dense].mean(0), log_cnt_u[is_ref][:, dense].std(0) + 1e-6
        meta["logcU_z"] = ((log_cnt_u[:, dense] - mu) / sd).mean(1)
    else:
        meta["logcR_z"], meta["logcU_z"] = np.zeros(n), np.zeros(n)
    off = np.where(np.isnan(on_lat), 0.0, 1 - on_lat)
    exact, heaped = lat_kind == 1, lat_kind == 2
    meta["off_exact_cnt"] = off[:, exact].sum(1) if exact.any() else np.zeros(n)
    meta["off_exact_frac"] = off[:, exact].mean(1) if exact.any() else np.zeros(n)
    meta["off_exact_any"] = (meta["off_exact_cnt"] > 0).astype(float)
    z, d = _zstat(off, heaped, is_ref)
    meta["off_heap_z"] = z
    meta["off_heap_frac"] = off[:, heaped].mean(1) if heaped.any() else np.zeros(n)
    meta["off_heap_d"] = d
    lattice_cols = lat_kind > 0
    meta["off_all_frac"] = off[:, lattice_cols].mean(1) if lattice_cols.any() else np.zeros(n)
    meta["n_exact"], meta["n_heap"] = np.full(n, exact.sum()), np.full(n, heaped.sum())
    meta["oor_cnt"], meta["oor_frac"] = oor.sum(1), oor.mean(1)
    every = np.ones(m, bool)
    meta["atmin_z"], meta["atmin_cnt"] = _zstat(at_min, every, is_ref)[0], at_min.sum(1)
    meta["atmax_z"], meta["atmax_cnt"] = _zstat(at_max, every, is_ref)[0], at_max.sum(1)
    ext = np.abs(uq - 0.5) * 2
    meta["ext_mean"], meta["ext_max"] = ext.mean(1), ext.max(1)
    for q in (0.01, 0.05):
        tail = (uq < q) | (uq > 1 - q)
        meta[f"tail{q}_z"] = _zstat(tail.astype(float), every, is_ref)[0]
    meta["mid_z"] = _zstat((np.abs(uq - 0.5) < 0.1).astype(float), every, is_ref)[0]
    meta["zq_abs_mean"], meta["zq_sq_mean"] = np.abs(zq).mean(1), (zq**2).mean(1)
    meta["raw_absmax"] = np.abs(A[num].values).max(1)
    return kind, zq, p_ref


def _categorical(A, cat, is_ref, is_pool, meta, cell):
    """Level frequencies, novel levels and novel level combinations; returns the level codes."""
    n, m = len(A), len(cat)
    n_ref, n_pool = int(is_ref.sum()), int(is_pool.sum())
    C = np.zeros((n, m), int)
    if not m:
        for k in CATEGORICAL_ZERO_KEYS:
            meta[k] = np.zeros(n)
        return C
    lf, lf_pool, novel, rare = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
    for j, c in enumerate(cat):
        v = A[c].astype(str).values
        codes, levels = pd.factorize(v)
        C[:, j] = codes
        cR = np.bincount(codes[is_ref], minlength=len(levels))[codes] - is_ref
        cU = np.bincount(codes[is_pool], minlength=len(levels))[codes] - is_pool
        lf[:, j] = np.log((cR + 0.5) / (n_ref - 1 + 1.0))
        lf_pool[:, j] = np.log((cU + 0.5) / (n_pool - 1 + 1.0))
        novel[:, j] = cR == 0
        rare[:, j] = v == "L_RARE"
        cell[f"{c}"] = codes
        cell[f"{c}__cR"] = np.log1p(cR)
        cell[f"{c}__cU"] = np.log1p(cU)
    mu, sd = lf[is_ref].mean(0), lf[is_ref].std(0) + 1e-6
    meta["cat_lf_z"] = ((lf - mu) / sd).mean(1)
    meta["cat_lf_min_z"] = ((lf - mu) / sd).min(1)
    llr = lf_pool - lf
    mu, sd = llr[is_ref].mean(0), llr[is_ref].std(0) + 1e-6
    meta["cat_llr_z"] = ((llr - mu) / sd).mean(1)
    meta["cat_nov"] = novel.sum(1)
    meta["cat_rare_z"] = _zstat(rare, np.ones(m, bool), is_ref)[0]

    key = pd.Series(list(map(tuple, C)))
    cR = key.map(key[is_ref].value_counts()).fillna(0).values - is_ref
    cU = key.map(key[is_pool].value_counts()).fillna(0).values - is_pool
    meta["combo_inR"] = (cR > 0) - (cR[is_ref] > 0).mean()
    meta["combo_logcR"] = np.log1p(cR) - np.log1p(cR[is_ref]).mean()
    meta["combo_inU"] = (cU > 0) - (cU[is_ref] > 0).mean()

    pair_novel, pair_pmi = [], []
    for a in range(m):
        for b in range(a + 1, m):
            s = pd.Series(C[:, a].astype(np.int64) * 100003 + C[:, b])
            c2 = s.map(s[is_ref].value_counts()).fillna(0).values - is_ref
            pair_novel.append(c2 == 0)
            pa = np.log(
                (np.bincount(C[is_ref, a], minlength=C[:, a].max() + 1)[C[:, a]] - is_ref + 0.5) / n_ref
            )
            pb = np.log(
                (np.bincount(C[is_ref, b], minlength=C[:, b].max() + 1)[C[:, b]] - is_ref + 0.5) / n_ref
            )
            pair_pmi.append(np.log((c2 + 0.5) / n_ref) - pa - pb)
    if pair_novel:
        pair_novel = np.array(pair_novel).T.astype(float)
        pair_pmi = np.array(pair_pmi).T
        meta["pair_nov_z"], meta["pair_nov_d"] = _zstat(
            pair_novel, np.ones(pair_novel.shape[1], bool), is_ref
        )
        mu, sd = pair_pmi[is_ref].mean(0), pair_pmi[is_ref].std(0) + 1e-6
        meta["pair_pmi_z"] = ((pair_pmi - mu) / sd).mean(1)
        meta["pair_pmi_min"] = ((pair_pmi - mu) / sd).min(1)
    else:
        for k in ["pair_nov_z", "pair_nov_d", "pair_pmi_z", "pair_pmi_min"]:
            meta[k] = np.zeros(n)
    return C


def _neighbours(A, num, C, kind, zq, is_ref, is_pool, meta, k_nn=6):
    """Nearest-neighbour distances, exact cell sharing with neighbours and the SMOTE segment test."""
    n, m_num, m_cat = len(A), len(num), C.shape[1]
    parts = [np.clip(zq, -3.5, 3.5)] if m_num else []
    for j in range(m_cat):
        onehot = np.zeros((n, C[:, j].max() + 1), np.float32)
        onehot[np.arange(n), C[:, j]] = 1.0
        parts.append(onehot * 1.2)
    E = np.hstack(parts).astype(np.float32)

    def knn(ref_mask, k=k_nn):
        d, i = NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(E[ref_mask]).kneighbors(E)
        gi = np.where(ref_mask)[0][i]
        D, I = np.zeros((n, k)), np.zeros((n, k), int)
        for r in range(n):
            keep = gi[r] != r
            D[r] = d[r][keep][:k]
            I[r] = gi[r][keep][:k]
        return D, I

    DR, IR = knn(is_ref)
    DU, IU = knn(is_pool)
    dnorm = np.sqrt(E.shape[1] if E.shape[1] else 1)
    for name, D in [("R", DR), ("U", DU)]:
        for k in (0, 1, 4):
            meta[f"d{name}{k + 1}"] = D[:, k] / dnorm
            meta[f"d{name}{k + 1}_q"] = ecdf_rank(D[is_ref, k], D[:, k])
    meta["dR12_ratio"] = DR[:, 0] / (DR[:, 1] + 1e-9)
    meta["dU12_ratio"] = DU[:, 0] / (DU[:, 1] + 1e-9)
    lrat = np.log((DU[:, 0] + 1e-6) / (DR[:, 0] + 1e-6))
    meta["dUR1_lr"] = lrat - np.median(lrat[is_ref])
    lrat = np.log((DU[:, 4] + 1e-6) / (DR[:, 4] + 1e-6))
    meta["dUR5_lr"] = lrat - np.median(lrat[is_ref])
    _, I_all = knn(is_ref | is_pool, 10)
    frac_pool = is_pool[I_all].mean(1)
    meta["knn_fracU"] = frac_pool - frac_pool[is_ref].mean()

    Xn = A[num].values if m_num else np.zeros((n, 0))
    fine = kind > 0 if m_num else np.zeros(0, bool)

    def share(I):
        best, best_fine = np.zeros(n), np.zeros(n)
        for k in range(I.shape[1]):
            eq = Xn == Xn[I[:, k]]
            eq_cat = (C == C[I[:, k]]).sum(1) if m_cat else 0
            best = np.maximum(best, (eq.sum(1) + eq_cat) / max(1, m_num + m_cat))
            if fine.any():
                best_fine = np.maximum(best_fine, eq[:, fine].mean(1))
        return best, best_fine

    b, bf = share(IR)
    meta["shareR"], meta["shareR_nc"], meta["shareR_q"] = (
        b - b[is_ref].mean(),
        bf - bf[is_ref].mean(),
        ecdf_rank(b[is_ref], b),
    )
    b, bf = share(IU)
    meta["shareU"], meta["shareU_nc"] = b - b[is_ref].mean(), bf - bf[is_ref].mean()

    if E.shape[1]:
        best = np.full(n, np.inf)
        for a in range(5):
            pa = E[IR[:, a]]
            for bb in range(a + 1, 5):
                ab = E[IR[:, bb]] - pa
                t = np.clip(((E - pa) * ab).sum(1) / ((ab * ab).sum(1) + 1e-9), 0, 1)
                dist = np.sqrt(((E - (pa + t[:, None] * ab)) ** 2).sum(1))
                best = np.minimum(best, dist / (DR[:, 0] + 1e-6))
        meta["seg_ratio"], meta["seg_ratio_q"] = best, ecdf_rank(best[is_ref], best)


def _dependency(A, feats, cat, is_ref, meta, cell):
    """How well each cell is predicted from the other cells of its row, by models fitted out of fold on R."""
    n = len(A)
    Xdf = A[feats].copy()
    for c in cat:
        Xdf[c] = pd.Categorical(Xdf[c].astype(str))
    S = np.zeros((n, len(feats)))
    S_lin = np.full((n, len(feats)), np.nan)
    folds = KFold(5, shuffle=True, random_state=0)
    idx_ref, idx_pool = np.where(is_ref)[0], np.where(~is_ref)[0]
    fold_pool = np.random.RandomState(17).randint(0, 5, len(idx_pool))
    for j, c in enumerate(feats):
        others = [f for f in feats if f != c]
        y = A[c]
        if (c in cat) or (y[is_ref].nunique() <= 12):
            codes, levels = pd.factorize(y.astype(str))
            cnt = np.bincount(codes[is_ref], minlength=len(levels))
            remap = np.where(cnt >= 8, np.arange(len(levels)), -1)
            keep = np.unique(remap[remap >= 0])
            index = {k: i for i, k in enumerate(keep)}
            yy = np.array([index.get(remap[k], len(keep)) for k in codes])
            n_cls = len(keep) + 1
            if len(keep) < 2:
                S[:, j] = 0.5
                continue
            prob = np.zeros((n, n_cls))
            for fi, (a, b) in enumerate(folds.split(idx_ref)):
                model = lgb.LGBMClassifier(**LGB_DEP).fit(Xdf[others].iloc[idx_ref[a]], yy[idx_ref[a]])

                def predict(ix):
                    p = np.full((len(ix), n_cls), 1e-4)
                    p[:, model.classes_] = model.predict_proba(Xdf[others].iloc[ix]).reshape(len(ix), -1)
                    return p

                prob[idx_ref[b]] = predict(idx_ref[b])
                if (fold_pool == fi).any():
                    prob[idx_pool[fold_pool == fi]] = predict(idx_pool[fold_pool == fi])
            surprise = -np.log(np.clip(prob[np.arange(n), yy], 1e-4, 1))
        else:
            yv = y.values.astype(float)
            pred, pred_lin = np.zeros(n), np.zeros(n)
            for fi, (a, b) in enumerate(folds.split(idx_ref)):
                model = lgb.LGBMRegressor(**LGB_DEP).fit(Xdf[others].iloc[idx_ref[a]], yv[idx_ref[a]])
                pred[idx_ref[b]] = model.predict(Xdf[others].iloc[idx_ref[b]])
                if (fold_pool == fi).any():
                    pred[idx_pool[fold_pool == fi]] = model.predict(
                        Xdf[others].iloc[idx_pool[fold_pool == fi]]
                    )
            res = yv - pred
            scale = np.median(np.abs(res[is_ref])) * 1.4826 + 1e-6
            surprise = np.abs(res) / scale
            for fi, (a, b) in enumerate(folds.split(idx_ref)):
                params = dict(LGB_DEP, n_estimators=200, linear_tree=True, linear_lambda=1.0)
                model = lgb.LGBMRegressor(**params).fit(Xdf[others].iloc[idx_ref[a]], yv[idx_ref[a]])
                pred_lin[idx_ref[b]] = model.predict(Xdf[others].iloc[idx_ref[b]])
                if (fold_pool == fi).any():
                    pred_lin[idx_pool[fold_pool == fi]] = model.predict(
                        Xdf[others].iloc[idx_pool[fold_pool == fi]]
                    )
            r2 = np.abs(yv - pred_lin)
            S_lin[:, j] = ecdf_rank(r2[is_ref], r2)
            cell[f"{c}__dl"] = S_lin[:, j]
        S[:, j] = ecdf_rank(surprise[is_ref], surprise)
        cell[f"{c}__dep"] = S[:, j]

    Sc = np.clip(S, 1e-4, 1 - 1e-4)
    meta["dep_mean"] = Sc.mean(1) - 0.5
    meta["dep_fisher"] = (-np.log(1 - Sc)).mean(1) - 1.0
    meta["dep_fisher_lo"] = (-np.log(Sc)).mean(1) - 1.0
    meta["dep_max"], meta["dep_min"] = Sc.max(1), Sc.min(1)
    meta["dep_top3"] = np.sort(Sc, 1)[:, -3:].mean(1)
    meta["dep_frac95"] = (Sc > 0.95).mean(1) - 0.05
    meta["dep_frac05"] = (Sc < 0.05).mean(1) - 0.05
    meta["dep_frac20"] = (Sc < 0.2).mean(1) - 0.2
    meta["dep_std"] = Sc.std(1)
    if np.isfinite(S_lin).any():
        Sl = np.clip(S_lin[:, np.isfinite(S_lin).all(0)], 1e-4, 1 - 1e-4)
        meta["depl_mean"] = Sl.mean(1) - 0.5
        meta["depl_fisher"] = (-np.log(1 - Sl)).mean(1) - 1.0
        meta["depl_fisher_lo"] = (-np.log(Sl)).mean(1) - 1.0
        meta["depl_max"] = Sl.max(1)
        meta["depl_top3"] = np.sort(Sl, 1)[:, -3:].mean(1)
        meta["depl_frac95"] = (Sl > 0.95).mean(1) - 0.05
    else:
        for k in ["depl_mean", "depl_fisher", "depl_fisher_lo", "depl_max", "depl_top3", "depl_frac95"]:
            meta[k] = np.zeros(n)


def pair_consistency(A, feats, is_ref, min_rate=0.6, strict=0.9, min_dup=0.3):
    """Rows whose value pair is unseen in R although both values are seen, over column pairs that are consistent in R.

    Generators reproduce each column's values but break exact combinations that real rows share.
    """
    n = len(A)
    codes, seen = {}, {}
    for c in feats:
        codes[c] = pd.factorize(A[c].values)[0].astype(np.int64)
        cnt = np.bincount(codes[c][is_ref], minlength=codes[c].max() + 1)
        seen[c] = (cnt[codes[c]] - is_ref) > 0
    candidates = [c for c in feats if seen[c][is_ref].mean() > min_dup]
    s_sum, s_exp, s_max = np.zeros(n), np.zeros(n), np.zeros(n)
    v_cnt, v_exp, v_var, v_strict = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    n_def, n_strict_def = np.zeros(n), np.zeros(n)
    col_viol = {c: np.zeros(n, np.float32) for c in feats}
    pairs = []
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            _, inv = np.unique(codes[a] * (codes[b].max() + 1) + codes[b], return_inverse=True)
            seen2 = (np.bincount(inv[is_ref], minlength=inv.max() + 1)[inv] - is_ref) > 0
            both = seen[a] & seen[b]
            nb = int((both & is_ref).sum())
            if nb < 100:
                continue
            p = seen2[is_ref & both].mean()
            if p < min_rate:
                continue
            viol = both & ~seen2
            sur = -np.log(1 - p + 1.0 / (nb + 1))
            s_sum += viol * sur
            s_exp += both * (1 - p) * sur
            s_max = np.maximum(s_max, viol * sur)
            v_cnt += viol
            v_exp += both * (1 - p)
            v_var += both * p * (1 - p)
            n_def += both
            if p >= strict:
                v_strict += viol
                n_strict_def += both
                col_viol[a] += viol
                col_viol[b] += viol
            pairs.append(p)
    meta = dict(
        pc_sur=s_sum - s_exp,
        pc_sur_max=s_max,
        pc_viol_z=(v_cnt - v_exp) / np.sqrt(v_var + 1.0),
        pc_viol_strict=v_strict,
        pc_viol_frac=(v_cnt - v_exp) / np.maximum(n_def, 1),
        pc_strict_frac=v_strict / np.maximum(n_strict_def, 1),
        t_pc_npairs=np.full(n, len(pairs)),
        t_pc_nstrict=np.full(n, sum(p >= strict for p in pairs)),
    )
    cell = {f"{c}__pv": v for c, v in col_viol.items() if v.any()}
    return meta, cell


def best_match(A, feats, is_ref, is_pool, chunk=128):
    """Largest surprisal-weighted share of a row's cells that equal one single other reference (or pool) row."""
    n, m = len(A), len(feats)
    C = np.column_stack([pd.factorize(A[c].values)[0] for c in feats]).astype(np.int32)
    base = is_ref | is_pool
    W = np.zeros((n, m), np.float32)
    for j in range(m):
        cnt = np.bincount(C[base, j], minlength=C[:, j].max() + 1).astype(np.float64)
        W[:, j] = np.log(base.sum() / np.maximum(cnt[C[:, j]], 0.5))
    total = W.sum(1) + 1e-9
    out = {}
    for name, ref in (("R", is_ref), ("U", is_pool)):
        ridx = np.where(ref)[0]
        Rc = C[ridx]
        pos = np.full(n, -1)
        pos[ridx] = np.arange(len(ridx))
        best, best_cnt = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for s in range(0, n, chunk):
            q, w = C[s : s + chunk], W[s : s + chunk]
            score = np.zeros((len(q), len(Rc)), np.float32)
            count = np.zeros((len(q), len(Rc)), np.int16)
            for j in range(m):
                eq = q[:, j, None] == Rc[None, :, j]
                score += eq * w[:, j, None]
                count += eq
            p = pos[s : s + chunk]
            has = p >= 0
            score[np.where(has)[0], p[has]] = -1.0
            arg = score.argmax(1)
            best[s : s + chunk] = score[np.arange(len(q)), arg]
            best_cnt[s : s + chunk] = count[np.arange(len(q)), arg]
        out[f"bm_{name}"] = best / total
        out[f"bm_{name}_cnt"] = best_cnt / m
    out["bm_gap"] = out["bm_U"] - out["bm_R"]
    return out


def build(table, ab_seed=None, flip=False, extra=None):
    """Fingerprint features of every reference and pool row of a table.

    Returns info (table, row_id, part, label), meta (row-level features), cell (cell-level features) and the column
    names. Parts: R reference, test, L labelled synthetic, H held-out real, X extra rows of our own generators.
    """
    train, test, feats, num, cat = load(table)
    synthetic = train[train.label != "real"].reset_index(drop=True)
    _, R, H = real_parts(table, ab_seed, flip)
    if extra is None:
        extra = R.iloc[:0]
    U = pd.concat(
        [test.assign(label="test"), synthetic, H, extra[["row_id"] + feats + ["label"]]], ignore_index=True
    )
    src = np.r_[["test"] * len(test), ["L"] * len(synthetic), ["H"] * len(H), ["X"] * len(extra)]
    n_ref, n_pool_all = len(R), len(U)
    A = pd.concat([R[feats], U[feats]], ignore_index=True)
    is_ref = np.r_[np.ones(n_ref, bool), np.zeros(n_pool_all, bool)]
    is_pool = np.r_[np.zeros(n_ref, bool), src != "X"]
    n = n_ref + n_pool_all
    meta, cell = {}, {}

    kind, zq, p_ref = _numeric(A, num, is_ref, is_pool, meta, cell)
    C = _categorical(A, cat, is_ref, is_pool, meta, cell)
    _neighbours(A, num, C, kind, zq, is_ref, is_pool, meta)
    _dependency(A, feats, cat, is_ref, meta, cell)
    pair_meta, pair_cell = pair_consistency(A, feats, is_ref)
    meta.update(pair_meta)
    cell.update(pair_cell)
    meta.update(best_match(A, feats, is_ref, is_pool))

    for k in list(meta):
        if k.startswith("ncol_"):
            meta["t_" + k] = meta.pop(k)
    for k in ("n_exact", "n_heap"):
        if k in meta:
            meta["t_" + k] = meta.pop(k)
    m_num = len(num)
    meta["t_nR"] = np.full(n, np.log(n_ref))
    meta["t_nU"] = np.full(n, np.log(int(is_pool.sum())))
    meta["t_nfeat"] = np.full(n, len(feats))
    meta["t_fcat"] = np.full(n, len(cat) / len(feats))
    meta["t_pR_mean"] = np.full(n, p_ref.mean() if m_num else 0)
    meta["t_fcont"] = np.full(n, (kind == 2).mean() if m_num else 0)
    meta["t_ffine"] = np.full(n, (kind == 1).mean() if m_num else 0)

    info = pd.DataFrame(
        dict(
            table=table,
            row_id=pd.concat([R.row_id, U.row_id], ignore_index=True).values,
            part=np.r_[["R"] * n_ref, src],
            label=np.r_[["real"] * n_ref, U.label.values],
        )
    )
    return (
        info,
        pd.DataFrame(meta).astype(np.float32),
        pd.DataFrame(cell).astype(np.float32),
        dict(cat=cat, num=num, feats=feats),
    )


def save(table):
    """Fingerprints of a table against all of its non-held-out real rows, for the cross-table and in-table models."""
    path = FEATURES / f"{table}.pkl"
    if path.exists():
        return True
    if out_of_time():
        return False
    atomic_pickle(build(table), path)
    print(table, "features", flush=True)
    return True


def load_saved(table):
    return pd.read_pickle(FEATURES / f"{table}.pkl")


def in_table_matrix(info, meta, cell, cols):
    """Design matrix of the in-table models of stage A.

    Exact leave-one-out counts are not exposed next to raw values (a tree could read 'count - 1' against 'count' and
    separate reference rows from pool rows); only binary seen / unseen flags of high-cardinality numerics are kept.
    """
    is_ref = (info.part == "R").values
    keep = {}
    for c in cols["feats"]:
        keep[c] = cell[c]
        for suffix in ("dep", "dl", "pv"):
            if f"{c}__{suffix}" in cell:
                keep[f"{c}__{suffix}"] = cell[f"{c}__{suffix}"]
        if c in cols["num"]:
            if f"{c}__on" in cell:
                keep[f"{c}__on"] = cell[f"{c}__on"]
            if cell.loc[is_ref, c].nunique() >= 60:
                keep[f"{c}__inR"] = (cell[f"{c}__cR"] > 0).astype(np.float32)
                keep[f"{c}__inU"] = (cell[f"{c}__cU"] > 0).astype(np.float32)
    row_meta = meta[[c for c in meta.columns if not c.startswith("t_") and c not in UNSAFE_META]]
    return pd.concat([row_meta, pd.DataFrame(keep)], axis=1)


def copy_matrix(info, meta, cell, cols):
    """Design matrix of the copy posterior of stage B: exchangeable features only, without any pool statistic."""
    is_ref = (info.part == "R").values
    keep = {}
    for c in cols["feats"]:
        keep[c] = cell[c]
        for suffix in ("dep", "dl", "pv"):
            if f"{c}__{suffix}" in cell:
                keep[f"{c}__{suffix}"] = cell[f"{c}__{suffix}"]
        if c in cols["num"]:
            if f"{c}__on" in cell:
                keep[f"{c}__on"] = cell[f"{c}__on"]
            if cell.loc[is_ref, c].nunique() >= 60:
                keep[f"{c}__inR"] = cell[f"{c}__cR"] > 0
    row_meta = meta[[c for c in meta if not c.startswith(POOL_META) and c not in UNSAFE_META]]
    X = pd.concat([row_meta, pd.DataFrame(keep)], axis=1)
    for c in X:
        if X[c].dtype == object or str(X[c].dtype) == "category":
            X[c] = pd.Categorical(X[c].astype(str)).codes
    return X.astype(np.float32)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    from .config import N_JOBS, TABLES, by_size, finish

    finish(all(Parallel(n_jobs=N_JOBS)(delayed(save)(t) for t in by_size(TABLES))))
