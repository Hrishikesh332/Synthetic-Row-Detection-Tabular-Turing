"""T13 (same data set as T03 and T16, see arith03.py): n hidden readings that are multiples of 0.1.  f10 = standard error, f03 = SD (4 decimals), f05 = excess kurtosis G2 (3 decimals), f08 = longest gap, f02 = slope.
(SD / SEM)^2 = n whole, the kurtosis is that of n whole numbers with exactly this SD (all sets are enumerated for n <= 9): 100 % of the released real rows, chance 4 % and 1 - 10 %.
feats(R, D): fitted on R only (shares of n, share of constant series, density of the kurtosis)"""

import numpy as np, pandas as pd
from arith03 import *

Z3 = dict(
    e=(-1.74742686, 0.001250287017),
    s=(-1.83956815, 0.000472745218),
    k=(-1.76127553, 0.000426574920),
    g=(-0.98819814, 0.000047392393),
)


def dec(X):
    e, a = steps(X.f10, *Z3['e'])
    s, b = steps(X.f03, *Z3['s'])
    k, c = steps(X.f05, *Z3['k'])
    return e, s, (k - 3333) / 1e3, (a > 0.2) | (b > 0.2) | (c > 0.2), X.f02.values - 0.040701


def feats(R, D):
    er, sr, kr, _, _ = dec(R)
    e, s, k, off, C = dec(D)
    lr, n, pi = ev_pair((er, sr), (e, s))
    m = sr > 0
    f0 = dens1(k, kr[m], 0.2)
    L = lattice(s, 1e-4, pi)
    Le = lattice(e, 1e-4, pi, window_e)
    z = (e == 0) | (s == 0)
    sk, _, _ = link(s, 1e-4, pi, L, k, 6e-4, f0)
    ek, _, _ = link(e, 1e-4, pi, Le, k, 6e-4, f0, W=window_e)
    nk = known(s, 1e-4, n, k, 6e-4, f0)
    zero = (e == 0) * 1 + (s == 0) * 1 + (np.abs(k) < 1e-6) * 1 + (np.abs(C) < 6e-7) * 1
    one = zero == 4
    q = lambda x: np.where(one, 2.0, np.where(z, FL, x))
    gap = (D.f08.values - Z3['g'][0]) / Z3['g'][1] / 17.3611
    co = C * (gap + 3) / np.maximum(s * 1e-4 * np.sqrt(np.maximum(n, 2) - 1.0), 0.02)
    tot = q(np.maximum(lr + np.where(lr > FL + 0.1, nk, np.maximum(sk, ek)), -12))
    F = dict(
        a13_all=np.where(off, -12, tot),
        a13_ss=np.where(off, FL, lr),
        a13_nk=q(nk),
        a13_sk=q(sk),
        a13_ek=q(ek),
        a13_s=np.where(z, 0, lg(L @ pi)),
        a13_e=np.where(z, 0, lg(Le @ pi)),
        a13_n=np.log(np.maximum(n, 0.5)),
        a13_zero=np.where(one, 1.0, np.where(z, -1.0, 0.0)),
        a13_nz=zero,
        a13_co=np.arcsinh(co),
        a13_mg=minute(gap),
    )
    F.update(donors(er, sr, e, s, 1e-4, pi, n))
    return pd.DataFrame(F).astype(np.float32)
