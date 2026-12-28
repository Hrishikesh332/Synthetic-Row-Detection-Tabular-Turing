"""Copy set: two separately fitted models of every mechanism, 900 rows each, fitted on the A half of a split.

FIRST_SET lists the mechanisms of the first copy set. Model 0 of these (and of G7_arff) keeps that set's seed key and
row ids, without a model suffix, so their rows are reproduced exactly. The G2 split search also needs model 0 of a few
background mechanisms that the final copy set does not use (G3_tv300, G9_q100, G7_arff).

    python -m tabturing.copies.copy_sets        # model-0 rows the G2 split search reads
"""

import zlib
from functools import partial

import numpy as np
from joblib import Parallel, delayed

from ..config import N_JOBS, SMOKE, TABLES, by_size, finish, out_of_time
from ..data import load, real_parts
from ..reference.generators import tvae
from .g2_split import vote_sampler
from .grids import round_to_grid, table_grids
from .mechanisms import (
    blow_up,
    clipped_ecdf,
    diffusion,
    quantile_knots,
    random_forest_density,
    sequential_cart,
    smeared_marginals,
    smote,
)
from .rows import read_rows, rows_path, write_rows

SPLITS = ("0", "0f", "1", "1f")
N_ROWS = 150 if SMOKE else 900


def _tvae(A, num, cat, n, rs, **kw):
    return tvae(A, num, cat, n, int(rs.randint(1 << 30)), **kw)


MECHANISMS = {
    "G1_c2": partial(sequential_cart, smooth_cat=0.2),
    "G1_c1": partial(sequential_cart, smooth_cat=0.1),
    "G3_tv300": partial(_tvae, epochs=300),
    "G3_tvr": partial(_tvae, epochs=300, noise=0.85, redraw=True),
    "G3_tvr900": partial(_tvae, epochs=900, noise=0.85, redraw=True),
    "G4_n20": partial(sequential_cart, leaf=20, smooth=0.03, smooth_cat=0.0, leaf_cat=5),
    "G4_n7": partial(sequential_cart, leaf=7, smooth=0.02, smooth_cat=0.0, leaf_cat=5),
    "G5_raw": partial(smote, standardise=False),
    "G5_std": smote,
    "G6_dd8k": partial(diffusion, steps=8000, hidden=512),
    "G6_lr3": partial(diffusion, steps=8000, hidden=512, lr=3e-4),
    "G7_arf": partial(random_forest_density, leaf=10),
    "G7_arff": partial(random_forest_density, finite=True),
    "G7_t100": partial(random_forest_density, trees=100, finite=True),
    "G8_bw3": partial(smeared_marginals, bw=0.3, s=0.25),
    "G8_bw5": partial(smeared_marginals, bw=0.5, s=0.25),
    "G8_bw3s": partial(smeared_marginals, bw=0.3, s=0.6),
    "G8_bw5s": partial(smeared_marginals, bw=0.5, s=0.6),
    "G9_q100": partial(quantile_knots, p=1.0),
    "G9_row": quantile_knots,
    "G9_q100c": clipped_ecdf,
}
G2_SAMPLERS = {"G2_va": dict(), "G2_vb": dict(temp=6.0, n_random=5, seed=1)}

FIRST_SET = [
    "G3_tv300",
    "G3_tv900",
    "G5_raw",
    "G5_std",
    "G6_dd8k",
    "G7_arf",
    "G8_bw3",
    "G9_q100",
    "G9_row",
    "G1_c2",
    "G1_c1",
    "G4_n20",
    "G4_n7",
    "G6_lr3",
    "G7_t100",
    "G8_bw5",
    "G2_va",
    "G2_vb",
    "G6_bl",
]
COPY_SET = [m for m in FIRST_SET if m not in ("G3_tv300", "G3_tv900", "G9_q100")] + [
    "G3_tvr",
    "G3_tvr900",
    "G8_bw3s",
    "G8_bw5s",
    "G9_q100c",
]
SEARCH_ROWS = [m for m in FIRST_SET if m not in ("G3_tv900", "G2_va", "G2_vb", "G6_bl")]
UNSUFFIXED = set(FIRST_SET) | {"G7_arff"}


def copy_rows(table, name, split, model):
    """Rows of one fitted model of a mechanism, generated on first use."""
    train, test, feats, num, cat = load(table)
    if rows_path(table, name, split, model).exists():
        return read_rows(table, name, split, model, cat)
    first = model == 0 and name in UNSUFFIXED
    key = f"{table}|{name}|{split}" if first else f"{table}|{name}|{split}|r{model}"
    rs = np.random.RandomState(zlib.crc32(key.encode()) % (2**31))
    A, _, _ = real_parts(table, int(split[0]), split.endswith("f"))
    if name == "G6_bl":
        D = copy_rows(table, "G6_dd8k", split, model)[num + cat]
        if model == 0:
            D = D.iloc[rs.permutation(len(D))]
        S = blow_up(D, A, num, cat, rs)
    elif name in G2_SAMPLERS:
        S = vote_sampler(table, **G2_SAMPLERS[name])(A, num, cat, N_ROWS, rs)
    else:
        S = MECHANISMS[name](A, num, cat, N_ROWS, rs)
    S = round_to_grid(S, num, cat, table_grids(table))[feats].reset_index(drop=True)
    prefix = name if first else f"{name}_r{model}"
    S.insert(0, "row_id", [f"{prefix}_{i}" for i in range(len(S))])
    S["label"] = "zoo_" + name
    write_rows(S, table, name, split, model)
    return read_rows(table, name, split, model, cat)


def search_jobs():
    jobs = [(t, m, s) for t in TABLES for s in SPLITS for m in SEARCH_ROWS]
    return jobs + [(t, "G7_arff", s) for t in TABLES for s in ("0", "0f")]


def search_job(table, name, split):
    if not rows_path(table, name, split, 0).exists():
        if out_of_time():
            return False
        copy_rows(table, name, split, 0)
    return True


if __name__ == "__main__":
    jobs = sorted(search_jobs(), key=lambda j: by_size(TABLES).index(j[0]))
    finish(all(Parallel(n_jobs=N_JOBS)(delayed(search_job)(t, m, s) for t, m, s in jobs)))
