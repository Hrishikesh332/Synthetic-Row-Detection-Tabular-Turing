"""In-table posterior over the copy set: one LightGBM per (table, A/B split) learns real vs every copy class on the
reference and copy rows, then scores the pool (test, labelled and held-out real rows).

    python -m tabturing.copies.posterior
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..config import N_JOBS, POSTERIOR, TABLES, by_size, finish, out_of_time
from ..data import load
from ..features import build, copy_matrix
from .copy_sets import COPY_SET, SPLITS, copy_rows

LGB = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.35,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=1,
)


def posterior(table, split, seeds=(0, 1)):
    out = POSTERIOR / f"{table}_{split}.pkl"
    if out.exists():
        return True
    if out_of_time():
        return False
    start = time.time()
    _, _, _, _, cat = load(table)
    E = pd.concat(
        [copy_rows(table, m, split, model) for m in COPY_SET for model in (0, 1)], ignore_index=True
    )
    for c in cat:
        E[c] = E[c].astype(str)
    info, meta, cell, cols = build(table, ab_seed=int(split[0]), flip=split.endswith("f"), extra=E)
    X = copy_matrix(info, meta, cell, cols)
    part, label, row_id = info.part.values, info.label.values, info.row_id.values
    if (part == "R").sum() * 2.5 < 3000:
        keep = label != "zoo_G9_row"
        part, label, row_id, X = part[keep], label[keep], row_id[keep], X[keep]
    train = (part == "R") | (part == "X")
    classes = ["real"] + sorted(set(label[part == "X"]))
    y = (
        pd.Series(np.where(part == "R", "real", label)[train])
        .map({c: i for i, c in enumerate(classes)})
        .values
    )
    w = 1.0 / np.bincount(y)[y]
    w /= w.mean()
    pool = np.isin(part, ["test", "L", "H"])
    P = np.zeros((pool.sum(), len(classes)))
    for s in seeds:
        model = lgb.LGBMClassifier(random_state=s, **LGB).fit(X[train], y, sample_weight=w)
        P += model.predict_proba(X[pool]) / len(seeds)
    Z = pd.DataFrame(P, columns=["zp_" + c.replace("zoo_", "") for c in classes])
    Z.insert(0, "label", label[pool])
    Z.insert(0, "part", part[pool])
    Z.insert(0, "row_id", row_id[pool])
    Z.insert(0, "table", table)
    out.parent.mkdir(parents=True, exist_ok=True)
    Z.to_pickle(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    print(table, split, f"copy posterior {time.time() - start:.0f}s", flush=True)
    return True


if __name__ == "__main__":
    finish(all(Parallel(n_jobs=N_JOBS)(delayed(posterior)(t, s) for t in by_size(TABLES) for s in SPLITS)))
