"""Cross-table models, trained leave-one-table-out on the labelled synthetic rows of the other 37 tables.

Detector: LightGBM on the zoo embedding plus the row fingerprints (labelled rows against held-out real rows), blended
with the embedding's own synthetic probability. Generator posterior: shrinkage LDA on the square-root mechanism mix
plus four range fingerprints, which has far fewer effective parameters than boosted trees and transfers better
across the ~40 labelled (table, generator) groups.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from ..config import GENS, N_JOBS, REFERENCE, TABLES
from ..features import load_saved
from .embedding import load_embedding

RANGE_FEATS = ["oor_frac", "atmin_z", "atmax_z", "tail0.01_z"]
LGB_DETECTOR = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
)


def load_meta():
    """Row info and meta features of every table, in table order."""
    parts = [load_saved(t) for t in TABLES]
    return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat(
        [p[1] for p in parts], ignore_index=True
    )


def load_inputs():
    """Pool rows of every table with their zoo embedding, derived log-odds and mechanism mix, and meta features."""
    I, M = load_meta()
    M.index = I.row_id.values
    Z = pd.concat([load_embedding(t) for t in TABLES], ignore_index=True)
    zc = [c for c in Z.columns if c.startswith("z")]
    Mz = M.loc[Z.row_id.values].reset_index(drop=True)
    info = Z[["table", "row_id", "part", "label"]].copy()
    F = pd.concat([Z[zc], Mz[[c for c in Mz.columns if not c.startswith("t_")]]], axis=1)
    zp = [c for c in zc if c.startswith("zp_")]
    P = Z[zp].clip(1e-4, 1)
    for c in zp[1:]:
        F["lo_" + c[3:]] = np.log(P[c] / P["zp_real"])
    F["zp_synth"] = 1 - Z["zp_real"]
    mix = P[zp[1:]].div(P[zp[1:]].sum(1), axis=0)
    for c in zp[1:]:
        F["zn_" + c[3:]] = mix[c]
    return info, F, zc


def detector_fold(table, I, F, cols):
    train = ((I.table != table) & I.part.isin(["H", "L"])).values
    y = (I.part[train] == "L").astype(int).values
    w = 1.0 / I[train].groupby(["table", "label"]).label.transform("size").values
    w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
    w /= w.mean()
    test = (I.table == table).values
    model = lgb.LGBMClassifier(**LGB_DETECTOR, random_state=0, verbose=-1, n_jobs=1)
    model.fit(F.loc[train, cols], y, sample_weight=w)
    return table, np.where(test)[0], model.predict_proba(F.loc[test, cols])[:, 1]


def lda_generator(I, F, shrink=0.9):
    """Leave-one-table-out generator posterior with equal class priors, as in the test tables."""
    mix = [c for c in F.columns if c.startswith("zn_")]
    X = np.c_[np.sqrt(F[mix].values), np.clip(np.nan_to_num(F[RANGE_FEATS].values.astype(float)), -8, 8)]
    labelled = (I.part == "L").values
    gen = pd.DataFrame(np.nan, index=I.index, columns=GENS)
    for t in TABLES:
        train, test = (I.table != t).values & labelled, (I.table == t).values
        scaler = StandardScaler().fit(X[train])
        y = I.label[train].str[1:].astype(int).values - 1
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink, priors=np.full(9, 1 / 9))
        lda.fit(scaler.transform(X[train]), y)
        p = np.full((test.sum(), 9), 1e-6)
        p[:, lda.classes_] = lda.predict_proba(scaler.transform(X[test]))
        gen.iloc[np.where(test)[0]] = p
    return gen


if __name__ == "__main__":
    I, F, zc = load_inputs()
    meta_cols = [c for c in F.columns if c not in zc and not c.startswith(("lo_", "zn_", "zp_"))]
    cols = [c for c in F.columns if c not in meta_cols] + meta_cols
    det = pd.Series(np.nan, index=I.index)
    for t, ix, p in Parallel(n_jobs=N_JOBS)(delayed(detector_fold)(t, I, F, cols) for t in TABLES):
        det.iloc[ix] = p
    rank = lambda s: s.groupby(I.table).rank(pct=True)
    det_glob = 0.5 * rank(pd.Series(F["zp_synth"].values, index=I.index)) + 0.5 * rank(det)
    gen_glob = lda_generator(I, F)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    pd.Series(det_glob.values, index=I.row_id.values).to_pickle(REFERENCE / "det_glob.pkl")
    pd.DataFrame(gen_glob.values, index=I.row_id.values, columns=GENS).to_pickle(REFERENCE / "gen_glob.pkl")
