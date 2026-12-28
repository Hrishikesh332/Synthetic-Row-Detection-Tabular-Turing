"""G1 as a disturbed real row: every number is replaced by the real value a few ranks away, every category redrawn with a small probability.
pert(A,num,cat,n,rs,w,shape,eps,q): shape 'u' uniform rank shift within +-w (share of the rows), 'g' normal with sd w, 'v' normal noise of w standard deviations on the value, then the nearest real value; q = share of the numbers disturbed; cats: 'marg' new level from the column's shares, 'uni' uniform over the levels, 'other' a different level"""

import numpy as np, pandas as pd


def pert(A, num, cat, n, rs, w=0.05, shape='u', eps=0.15, q=1.0, cats='marg', tie='rand'):
    A = A.reset_index(drop=True)
    m = len(A)
    r = rs.randint(0, m, n)
    S = {}
    for c in A.columns:
        if c in num:
            y = A[c].values.astype(float)
            o = (
                np.argsort(y + 0 * rs.rand(m), kind='stable')
                if tie != 'rand'
                else np.lexsort((rs.rand(m), y))
            )
            rk = np.empty(m, int)
            rk[o] = np.arange(m)
            s = y[o]
            if shape == 'v':
                v = y[r] + w * y.std() * rs.randn(n)
                i = np.searchsorted(s, v).clip(1, m - 1)
                z = np.where(np.abs(s[i] - v) < np.abs(s[i - 1] - v), s[i], s[i - 1])
            elif shape == 'z':
                from scipy.stats import norm

                k = (
                    np.floor(norm.cdf(norm.ppf((rk[r] + 0.5) / m) + w * rs.randn(n)) * m)
                    .astype(int)
                    .clip(0, m - 1)
                )
                z = s[k]
            elif shape == 'b':
                B = int(w)
                b = (rk[r] * B) // m
                lo = np.ceil(b * m / B)
                hi = np.ceil((b + 1) * m / B)
                k = np.minimum(np.floor(lo + rs.rand(n) * (hi - lo)).astype(int), m - 1)
                z = s[k]
            elif shape == 'l':
                d = w * rs.laplace(size=n) / 2**0.5 * m
                k = rk[r] + np.round(d).astype(int)
                k = np.where(k < 0, -k, k)
                k = np.where(k > m - 1, 2 * (m - 1) - k, k).clip(0, m - 1)
                z = s[k]
            else:
                d = (rs.uniform(-w, w, n) if shape == 'u' else w * rs.randn(n)) * m
                k = rk[r] + np.round(d).astype(int)
                k = np.where(k < 0, -k, k)
                k = np.where(k > m - 1, 2 * (m - 1) - k, k).clip(0, m - 1)
                z = s[k]
            S[c] = np.where(rs.rand(n) < q, z, y[r])
        elif c in cat:
            y = A[c].astype(str).values
            lv = np.unique(y)
            f = rs.rand(n) < eps
            z = y[rs.randint(0, m, n)] if cats == 'marg' else lv[rs.randint(0, len(lv), n)]
            S[c] = np.where(f, z, y[r])
    return pd.DataFrame(S)
