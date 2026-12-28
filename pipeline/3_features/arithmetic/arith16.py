"""T16 (same data set as T03 and T13, see arith03.py): n hidden readings that are multiples of 0.1.  f03 = standard error, f07 = SD, f01 = excess kurtosis G2 (4 decimals), f06 = skewness G1 (5 decimals), f08 = longest gap, f09 = slope, f11 = duration.
(SD / SEM)^2 = n whole, SD^2 n (n-1) * 100 = n Q - T^2, kurtosis and skewness are those of n whole numbers with exactly this SD (all sets are enumerated for n <= 9, sums of third and fourth powers for larger n): 100 % of the released real rows, chance 0.3 %, 5 %, 1 % and 3 %.
feats(R, D): fitted on R only (shares of n, share of constant series, densities of kurtosis and skewness)"""

import numpy as np, pandas as pd
from arith03 import *

Z6 = dict(
    e=(-1.81165202, 0.000127505436),
    s=(-1.89193286, 0.000048498489),
    k=(-1.74630716, 0.000042961598),
    d=(-0.85515652, 0.000031571181),
    g=(-0.974215, 0.00082556),
)


def dec(X):
    e, a = steps(X.f03, *Z6['e'])
    s, b = steps(X.f07, *Z6['s'])
    k, c = steps(X.f01, *Z6['k'])
    return (
        e,
        s,
        (k - 33333) / 1e4,
        (X.f06.values + 0.628598) / 1.076716,
        (a > 0.2) | (b > 0.2) | (c > 0.2),
        X.f09.values - 0.035870,
    )


def feats(R, D):
    er, sr, kr, gr, _, _ = dec(R)
    e, s, k, g, off, C = dec(D)
    lr, n, pi = ev_pair((er, sr), (e, s))
    m = sr > 0
    f0, fg = dens1(k, kr[m], 0.2), dens1(g, gr[m], 0.1)
    L = lattice(s, 1e-5, pi)
    Le = lattice(e, 1e-5, pi, window_e)
    z = (e == 0) | (s == 0)
    sk, sg, sb = link(s, 1e-5, pi, L, k, 6e-5, f0, g, 7e-6, fg)
    ek, eg, eb = link(e, 1e-5, pi, Le, k, 6e-5, f0, g, 7e-6, fg, W=window_e)
    zero = (
        (e == 0) * 1 + (s == 0) * 1 + (np.abs(k) < 1e-6) * 1 + (np.abs(g) < 3e-6) * 1 + (np.abs(C) < 6e-7) * 1
    )
    one = zero == 5
    q = lambda x: np.where(one, 2.0, np.where(z, FL, x))
    gap = (D.f08.values - Z6['g'][0]) / Z6['g'][1]
    dur = (D.f11.values - Z6['d'][0]) / Z6['d'][1] / 17.3611
    r, sl = gaps(n, gap, dur)
    co = C * (dur + 3) / np.maximum(s * 1e-5 * np.sqrt(np.maximum(n, 2) - 1.0), 0.02)
    nb = known(s, 1e-5, n, k, 6e-5, f0, g, 7e-6, fg)
    tot = q(np.maximum(lr + np.where(lr > FL + 0.1, nb, np.maximum(sb, eb)), -12))
    F = dict(
        a16_all=np.where(off, -12, tot),
        a16_nb=q(nb),
        a16_ss=np.where(off, FL, lr),
        a16_sk=q(sk),
        a16_sg=q(sg),
        a16_sb=q(sb),
        a16_ek=q(ek),
        a16_eg=q(eg),
        a16_eb=q(eb),
        a16_s=np.where(z, 0, lg(L @ pi)),
        a16_e=np.where(z, 0, lg(Le @ pi)),
        a16_n=np.log(np.maximum(n, 0.5)),
        a16_zero=np.where(one, 1.0, np.where(z, -1.0, 0.0)),
        a16_nz=zero,
        a16_gd=r,
        a16_gn=sl,
        a16_co=np.arcsinh(co),
        a16_mg=minute(gap),
        a16_md=minute(dur + 0.33),
        a16_kg=np.minimum(k - g * g, 9.0),
    )
    return pd.DataFrame(F).astype(np.float32)
