"""TabDDPM and adversarial random forest from synthcity (Apache-2.0) as two more zoo generators.

Integer-typed columns (exact lattice that no test row leaves) are passed as integers and float-typed columns as floats,
so the library's own dtype handling acts as it would on the raw data. Runs in the synthcity environment
(requirements/synthcity.txt):

    python -m tabturing.reference.synthcity_zoo T01,T02 0
"""

import logging
import sys
import zlib

import numpy as np
import torch

if not hasattr(torch.nn, "RMSNorm"):
    torch.nn.RMSNorm = torch.nn.LayerNorm
torch.set_num_threads(1)

from ..config import SMOKE, ZOO, finish, out_of_time
from ..data import dominant_lattice, float_typed_columns, load, real_parts

N_ROWS = 100 if SMOKE else 300
PLUGINS = ["ddpm", "arf"]


def generate(table, plugin, ab_seed, flip):
    name = "sc" + plugin
    path = ZOO / f"{table}_{name}_ab{ab_seed}{'f' if flip else ''}.csv"
    if path.exists():
        return
    logging.disable(logging.CRITICAL)
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader

    train, test, feats, num, cat = load(table)
    A, _, _ = real_parts(table, ab_seed, flip)
    seed = zlib.crc32(f"{table}|{name}|{ab_seed}|{flip}".encode()) % 100000
    np.random.seed(seed)
    torch.manual_seed(seed)
    df = A[feats].copy()
    float_cols = float_typed_columns(table)
    lattices = {}
    for c in num:
        dl = dominant_lattice(A[c].values)
        if dl is not None and dl[2] >= 0.995 and not float_cols.get(c, False):
            df[c] = np.round((df[c].values - dl[0]) / dl[1]).astype(np.int64)
            lattices[c] = dl
    for c in cat:
        df[c] = df[c].astype(str)
    smoke = dict(ddpm=dict(n_iter=20), arf=dict(num_trees=5, max_iters=2)) if SMOKE else {}
    model = Plugins().get(plugin, random_state=seed, **smoke.get(plugin, {}))
    model.fit(GenericDataLoader(df))
    S = model.generate(count=N_ROWS).dataframe()[feats]
    for c, dl in lattices.items():
        S[c] = dl[0] + dl[1] * S[c].astype(float)
    for c in num:
        S[c] = np.round(S[c].astype(float), 6)
    for c in cat:
        S[c] = S[c].astype(str)
    S.insert(0, "row_id", [f"zoo_{name}_{i}" for i in range(len(S))])
    S["label"] = "zoo_" + name
    ZOO.mkdir(parents=True, exist_ok=True)
    S.to_csv(path.with_name(path.name + ".tmp"), index=False)
    path.with_name(path.name + ".tmp").replace(path)


if __name__ == "__main__":
    tables, ab_seed = sys.argv[1].split(","), int(sys.argv[2])
    for flip in (False, True):
        for t in tables:
            for plugin in PLUGINS:
                if not (ZOO / f"{t}_sc{plugin}_ab{ab_seed}{'f' if flip else ''}.csv").exists():
                    finish(not out_of_time())
                    generate(t, plugin, ab_seed, flip)
                    print(t, plugin, ab_seed, flip, flush=True)
