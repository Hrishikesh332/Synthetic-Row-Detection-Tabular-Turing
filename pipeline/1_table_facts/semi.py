"""Likely-real test rows as extra reference rows. Each test row joins with probability p(real), calibrated so that the expected real share of the table is PI; sampling with calibrated
probabilities keeps the added rows an unbiased sample of the real distribution. A row that joins is always described and scored without itself (leave-one-out / other fold)."""

import os
from pool import *

PI = 0.77
STAGE = os.environ.get('STAGE', 's7')


def preal(t, tag=STAGE, pi=PI):
    """calibrated P(real) of the test rows from a stage-1 posterior trained with equal class weights"""
    Z = z7(t) if tag == 's7' else pd.read_pickle(f'z/{tag}_{t}.pkl')
    Z = Z[Z.part == 'test'].reset_index(drop=True)
    g = [c for c in Z if c.startswith('zp_') and c != 'zp_real']
    lo = np.log(Z.zp_real.values + 1e-6) - np.log(Z[g].sum(1).values / 9 + 1e-6)
    a, b = -15.0, 15.0
    for _ in range(60):
        c = (a + b) / 2
        m = (1 / (1 + np.exp(-(lo + c)))).mean()
        a, b = (c, b) if m < pi else (a, c)
    return 1 / (1 + np.exp(-(lo + c)))


def collapse(Z, CL):
    """one column per class; v17's file has one column per mechanism (zp_G1_c1, zp_G1_c2, .., zp_G6_bl = blown-up G6 rows)"""
    cl = lambda c: 'real' if c == 'zp_real' else 'G6b' if c in ('zp_G6_bl', 'zp_G6b') else c[3:5]
    z = [c for c in Z if c.startswith('zp_')]
    assert all(cl(c) in CL for c in z)
    return np.column_stack(
        [
            Z[[c for c in z if cl(c) == k]].sum(1).values if any(cl(c) == k for c in z) else np.zeros(len(Z))
            for k in CL
        ]
    )


def post(t, CL, tag=STAGE, pi=PI):
    """prior-corrected class posterior of the test rows: P(real) as in preal, the rest split by the stage-1 posterior"""
    Z = z7(t) if tag == 's7' else pd.read_pickle(f'z/{tag}_{t}.pkl')
    Z = Z[Z.part == 'test'].reset_index(drop=True)
    P = collapse(Z, CL)
    r = preal(t, tag, pi)
    S = np.nan_to_num(P[:, 1:] / (P[:, 1:].sum(1, keepdims=True) + 1e-9))
    return np.column_stack([r, S * (1 - r)[:, None]])


def held(t, k, full=None):
    """SEMH > 0, exact splits (30-69, 300-499) only: the likely-real test rows of split k that are kept out of the reference and serve as extra real training examples (a network never scores a test row it was trained on)"""
    from prod import FULL as f_, sem_cut

    f_ = f_ if full is None else full
    h = float(os.environ.get('SEMH', 0))
    n = len(pd.read_pickle(os.environ['SEMP'])[t])
    if h <= 0 or not f_ or not (30 <= k < 70 or 300 <= k < 500 or 1000 <= k < 2000):
        return np.zeros(n, bool)
    return sem_cut(t, k) & (np.random.RandomState(9700 + 17 * k + int(t[1:])).rand(n) < h)


def sem_mask(t, k, frac=1.0, tag=STAGE):
    if os.environ.get('SEMP') and 200 <= k < 300:
        from prod import FULL as f_, sem_cut, pool_A

        if f_:
            m = sem_cut(t, k).copy()
            m[pool_A(t, k)[1]] = False
            return m
    if os.environ.get('SEMP'):
        from prod import FULL as f_, semp

        p, lo, hi = semp(t, k)
        r = np.random.RandomState(9000 + 17 * k + int(t[1:]) + (500000 if f_ else 0))
        m = p > lo + (hi - lo) * r.rand()
        m = m & ~held(t, k) if float(os.environ.get('SEMH', 0)) > 0 else m
        q = float(os.environ.get('REFS', 1))
        return (
            m
            if q >= 1
            else m
            & (
                (
                    np.random.RandomState(9100 + 17 * k + int(t[1:]) + 1000003 * int(os.environ['REFD']))
                    if os.environ.get('REFD')
                    else r
                ).rand(len(m))
                < q
            )
        )
    p = preal(t, tag)
    return np.random.RandomState(9000 + 17 * k + int(t[1:])).rand(len(p)) < p * frac


if __name__ == '__main__':
    for t in TABLES:
        p = preal(t)
        print(
            t,
            len(p),
            'p(real) deciles',
            np.round(np.quantile(p, [0.02, 0.1, 0.2, 0.3, 0.5, 0.9]), 2),
            'sampled',
            sem_mask(t, 0).sum(),
            'expected synthetic among them %.0f' % (p * (1 - p)).sum(),
        )
