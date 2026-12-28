"""stored fits of f425-485, f1000-1048, f1600-1704 and f1900-1901 were packed (packx.py) with two versions of generator 7, half and half: 410 rows of the right one (leaf size 10), 410 rows of an older variant that lies too close to its fit rows (out/nnstat.py), shuffled with the number of the fit as seed.
mixed(k): is the fit concerned     wrong(k,m,n): mask of the first m of the n stored rows that belong to the older variant"""

import numpy as np


def mixed(k):
    k = int(k)
    return 425 <= k < 500 or 1000 <= k < 1100 or 1600 <= k < 2000


def wrong(k, m, n=820):
    return np.random.RandomState(int(k)).permutation(n)[:m] >= n // 2


def plain(y, F):
    """the same for the arrays of the plain-value networks (y = 1..9, F = fit)"""
    w = np.zeros(len(y), bool)
    i = np.where(np.asarray(y) == 7)[0]
    f = np.asarray(F)[i].astype(int)
    for k in np.unique(f):
        if mixed(k):
            j = i[f == k]
            assert len(j) == 820, (k, len(j))
            w[j] = wrong(k, 820)
    return w
