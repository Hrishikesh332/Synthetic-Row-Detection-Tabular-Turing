"""size of the hidden fit set of a table (out/ntab.pkl: candidates N with weights): N/4 rows"""

import numpy as np, pandas as pd, functools


@functools.lru_cache(None)
def _n():
    return pd.read_pickle('out/ntab.pkl')


def fitn(t):
    N, S, w = _n()[t]
    return int(round(float(np.asarray(N)[int(np.argmax(w))]) / 4))
