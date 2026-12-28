"""Zoo embedding: which known generator a row looks like, inside its own table.

For each table and A/B split, the features are computed against reference half B, and an in-table model learns to
tell the reference rows from each zoo generator's rows (fitted on half A). Its posterior over {real, zoo generators}
for every pool row, plus one-vs-real scores per generator, averaged over the four splits, is the embedding Z.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..config import N_JOBS, TABLES, ZOO, atomic_pickle, by_size, finish, out_of_time
from ..data import load
from ..features import build, in_table_matrix
from .generators import OWN, zoo_path

ZOO_GENERATORS = OWN + ["scddpm", "scarf"]
LGB_MULTI = dict(
    n_estimators=250,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=1,
)
LGB_ONE_VS_REAL = dict(LGB_MULTI, n_estimators=150, class_weight="balanced", random_state=0)


def embed_split(table, ab_seed, flip, seeds=(0, 1)):
    extra = pd.concat(
        [pd.read_csv(zoo_path(table, g, ab_seed, flip)) for g in ZOO_GENERATORS], ignore_index=True
    )
    for c in load(table)[4]:
        extra[c] = extra[c].astype(str)
    info, meta, cell, cols = build(table, ab_seed=ab_seed, flip=flip, extra=extra)
    X = in_table_matrix(info, meta, cell, cols)
    part, lab = info.part.values, info.label.values
    train = (part == "R") | (part == "X")
    y_lab = np.where(part == "R", "real", lab)[train]
    classes = ["real"] + sorted(set(y_lab) - {"real"})
    y = pd.Series(y_lab).map({c: i for i, c in enumerate(classes)}).values
    w = pd.Series(y).map(1.0 / pd.Series(y).value_counts()).values
    w = w / w.mean()
    pool = np.isin(part, ["test", "L", "H"])
    P = np.zeros((pool.sum(), len(classes)))
    for s in seeds:
        model = lgb.LGBMClassifier(**LGB_MULTI, random_state=s).fit(X[train], y, sample_weight=w)
        P += model.predict_proba(X[pool]) / len(seeds)
    B = np.zeros((pool.sum(), len(classes) - 1))
    for k, c in enumerate(classes[1:]):
        rows = (part == "R") | (lab == c)
        model = lgb.LGBMClassifier(**LGB_ONE_VS_REAL).fit(X[rows], (lab[rows] == c).astype(int))
        B[:, k] = model.predict_proba(X[pool])[:, 1]
    Z = pd.DataFrame(P, columns=["zp_" + c.replace("zoo_", "") for c in classes])
    for k, c in enumerate(classes[1:]):
        Z["zb_" + c.replace("zoo_", "")] = B[:, k]
    Z.insert(0, "row_id", info.row_id.values[pool])
    Z.insert(1, "part", part[pool])
    Z.insert(2, "label", lab[pool])
    Z.insert(0, "table", table)
    return Z


def half_path(table, ab_seed):
    return ZOO / "halves" / f"Z_{table}_ab{ab_seed}.pkl"


def embed_half(table, ab_seed):
    """Embedding of one A/B seed (both flips), cached on disk; False if the deadline has passed."""
    path = half_path(table, ab_seed)
    if path.exists():
        return True
    if out_of_time():
        return False
    a, b = embed_split(table, ab_seed, False), embed_split(table, ab_seed, True)
    assert (a.row_id.values == b.row_id.values).all()
    cols = [c for c in a.columns if c.startswith("z")]
    z = a.copy()
    z[cols] = (a[cols].values + b[cols].values) / 2
    atomic_pickle(z, path)
    print(table, "embedding ab", ab_seed, flush=True)
    return True


def save_embedding(table, halves):
    cols = [c for c in halves[0].columns if c.startswith("z")]
    z = halves[0].copy()
    z[cols] = np.mean([h[cols].values for h in halves], axis=0)
    atomic_pickle(z, ZOO / f"Z_{table}.pkl")


def load_embedding(table):
    return pd.read_pickle(ZOO / f"Z_{table}.pkl")


if __name__ == "__main__":
    jobs = [(t, ab) for t in by_size(TABLES) for ab in (0, 1)]
    finish(all(Parallel(n_jobs=N_JOBS)(delayed(embed_half)(t, ab) for t, ab in jobs)))
    for t in TABLES:
        save_embedding(t, [pd.read_pickle(half_path(t, ab)) for ab in (0, 1)])
