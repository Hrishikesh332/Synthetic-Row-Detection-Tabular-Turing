"""T29: every row describes a hidden series of n = 178 .. 212 values (n is in no column).
  f01 = 100000 j / n (share of a kind of value; all 1,388 released real rows with a share strictly between 0 and 1 obey, chance about 6 % for a random value, 39 % near 1 / n)
  f06 = 2 * median of the series: it can be odd only when n is even (0 of 670 rows with odd n, 37 % with even n);  f07 / 10 = sd, f12 / 100 = lower part of the sd
  second series: f03 = 75 % quantile, f09 = 95 % quantile, f15 = top value (all 0.1), f05 = quartile distance, f11 = mean (0.01).  From this follow order relations without an exception in the released real rows.
feats(R, D): zeros and steps are constants of the released real rows; the limits of the order relations are the smallest margins of R.
  a29_all log evidence, a29_shr share test, a29_par parity test, a29_nf number of possible n, a29_n their mean, a29_j;  b_*: signed margins of the order relations (negative = broken), b_bad number of broken ones, b_min the worst"""

import numpy as np, pandas as pd

C = dict(
    f01=(-0.46852794, 3.2647953367e-05),
    f02=(-0.046713287, 2.8419978214e-06),
    f03=(-1.001786432, 0.00066725939037),
    f04=(-0.047644877, 2.3008852029e-06),
    f05=(-0.721783755, 0.00010693120666),
    f06=(-1.08459502, 0.00077796529798),
    f07=(-0.951394279, 0.00041868640672),
    f08=(-0.377850091, 4.3296489996e-05),
    f09=(-0.800134708, 0.00026957862518),
    f10=(-8.416731585, 5.4435943661e-05),
    f11=(-1.024484486, 8.3789430769e-05),
    f12=(-0.870999154, 8.7137226979e-05),
    f13=(-4.313224093, 4.5661768519e-05),
    f15=(-0.802228856, 0.00023100792356),
)
N = np.arange(178, 213)
BAD = -6.0
_fit = np.zeros((100001, len(N)), bool)
for i, n in enumerate(N):
    _fit[np.rint(1e5 * np.arange(n + 1) / n).astype(int), i] = True
_any = _fit.any(1).astype(float)
_c = np.r_[0, np.cumsum(_any)]
_i = np.arange(100001)
_l = np.maximum(_i - 60, 0)
_h = np.minimum(_i + 61, 100001)
CH = np.clip((_c[_h] - _c[_l]) / (_h - _l), 0.02, 1.0)


def _marg(K):
    """margins of the relations, all >= 0 (up to rounding) for real rows"""
    q75 = 10.0 * K['f03']
    q25 = q75 - K['f05']
    q95 = 10.0 * K['f09']
    top = 10.0 * K['f15']
    mean = 1.0 * K['f11']
    med = 1.0 * K['f06']
    sd = 1.0 * K['f07']
    low = 1.0 * K['f12']
    s = 5.0 + 0.05 * q75
    return dict(
        q25=(q25, s),
        q95=(q95 - q75, s),
        top=(top - q95, 5.0 + 0.05 * q95),
        mlo=(mean - (0.5 * q25 + 0.25 * q75), 5.0 + 0.05 * mean),
        mhi=(0.25 * q25 + 0.5 * q75 + 0.2 * q95 + 0.05 * top - mean, 5.0 + 0.05 * mean),
        lmed=(25.3 * med - low, 20.0 + 1.0 * med),
        sdl=(sd / 10.0 - low / 100.0 / np.sqrt(2.0), 0.3 + 0.02 * sd / 10.0),
    )


def feats(R, D):
    KD = {c: np.rint((D[c].values.astype(float) - z) / s) for c, (z, s) in C.items()}
    KR = {c: np.rint((R[c].values.astype(float) - z) / s) for c, (z, s) in C.items()}
    o = {}
    k = np.clip(KD['f01'], 0, 100000).astype(int)
    F = _fit[k]
    inn = (k > 0) & (k < 100000)
    nf = F.sum(1)
    shr = np.where(inn, np.where(nf > 0, -np.log(CH[k]), BAD), 0.0)
    odd = np.mod(KD['f06'], 2) == 1
    ev = (F & (N % 2 == 0)).any(1)
    od = (F & (N % 2 == 1)).any(1)
    onlyo = inn & od & ~ev
    onlye = inn & ev & ~od
    par = np.where(
        odd & onlyo,
        BAD,
        np.where(
            odd & onlye,
            np.log(0.375 / 0.19),
            np.where(~odd & onlyo, np.log(1 / 0.81), np.where(~odd & onlye, np.log(0.625 / 0.81), 0.0)),
        ),
    )
    n = np.where(inn & (nf > 0), (F * N).sum(1) / np.maximum(nf, 1), 195.0)
    MR = _marg(KR)
    MD = _marg(KD)
    B = {}
    bad = np.zeros(len(k))
    worst = np.full(len(k), 9.0)
    for a, (m, s) in MD.items():
        mr, sr = MR[a]
        lim = min(float(np.quantile(mr / sr, 0.001)), 0.0) - 0.12
        x = m / s
        B['b_' + a] = np.sign(x) * np.log1p(np.abs(x))
        bad += x < lim
        worst = np.minimum(worst, x - lim)
    al = shr + par + np.where(bad > 0, -3.0 - 3.0 * np.minimum(bad, 3), 0.3)
    o = dict(
        a29_all=al,
        a29_shr=shr,
        a29_par=par,
        a29_nf=np.where(inn, nf, -1),
        a29_n=n,
        a29_j=np.where(inn, np.rint(k * n / 1e5), np.where(k > 0, 999, 0)),
        b_bad=bad,
        b_min=np.sign(worst) * np.log1p(np.abs(worst)),
        **B
    )
    return pd.DataFrame(o, index=D.index).astype(np.float32)
