"""Copy rows on disk: one gzip CSV per (table, mechanism, A/B split, fitted model)."""

import pandas as pd

from ..config import ROWS


def rows_path(table, name, split, model):
    return ROWS / f"{table}_{name}_{split}_m{model}.csv.gz"


def read_rows(table, name, split, model, cat):
    return pd.read_csv(rows_path(table, name, split, model), dtype={c: str for c in cat})


def write_rows(S, table, name, split, model):
    path = rows_path(table, name, split, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    S.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
