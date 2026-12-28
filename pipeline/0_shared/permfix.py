"""level columns of the group raw (rw_*_L#) are numbered by frequency; levels with equal frequency got a different order on another machine.  Finds columns whose values for the test rows do not agree with the scoring pass f80 although they do in the other fits, and puts them back in order.
python out/permfix.py GROUPS TABLES WORKERS [WRITE]      folders {g}_t and {g}_tg; originals kept in perm_old/"""

import sys, os, re, glob

a_ = sys.argv
sys.argv = ['x']
sys.path.insert(0, '.')
from joblib import Parallel, delayed
from common_i import *
import warnings

warnings.filterwarnings('ignore')
WR = len(a_) > 4 and a_[4] == 'WRITE'


def job(g, t):
    import sys as s_

    s_.argv = ['x']
    import common_i, pandas as pd, numpy as np, os, glob, re, shutil

    f0 = f'{g}_x/{t}_f80_a.pkl'
    if not os.path.exists(f0):
        return []
    W = pd.read_pickle(f0)['test']
    W0 = np.nan_to_num(W.values.astype(float), nan=-9.0)
    out = []
    for d in (f'{g}_t', f'{g}_tg'):
        for f in sorted(glob.glob(f'{d}/{t}_f*_a.pkl')):
            Z = pd.read_pickle(f)
            X = Z.get('test')
            if X is None or len(X) != len(W):
                continue
            c = [x for x in W.columns if x in X.columns]
            miss = (len(W.columns) - len(c), X.shape[1] - len(c))
            A = np.nan_to_num(X[c].values.astype(float), nan=-9.0)
            B = np.nan_to_num(W[c].values.astype(float), nan=-9.0)
            df = np.abs(A - B).mean(0)
            s = B.std(0) + 1e-9
            J = np.where(df > 0.25 * s)[0]
            if not len(J):
                if any(miss):
                    out.append((g, t, d, os.path.basename(f)[4:-6], 'missing', miss))
                continue
            P = {}
            left = []
            for j in J:
                k = [i for i in J if np.abs(A[:, i] - B[:, j]).max() < 1e-3]
                (P.__setitem__(j, k[0]) if k else left.append(c[j]))
            ok = len(P) and len(set(P.values())) == len(P)
            out.append(
                (
                    g,
                    t,
                    d,
                    os.path.basename(f)[4:-6],
                    'swap' if ok else 'other',
                    [c[j] for j in P][:6],
                    'left',
                    len(left),
                    left[:3],
                    miss,
                )
            )
            if WR and ok:
                o = f'big/perm_old/{d}'
                os.makedirs(o, exist_ok=True)
                shutil.copy(f, o) if not os.path.exists(f'{o}/{os.path.basename(f)}') else None
                for k in Z:
                    V = Z[k]
                    N = V.copy()
                    for j, i in P.items():
                        N[c[j]] = V[c[i]].values
                    Z[k] = N
                pd.to_pickle(Z, f)
    return out


if __name__ == '__main__':
    R = [
        r
        for o in Parallel(int(a_[3]))(
            delayed(job)(g, t)
            for g in a_[1].split(',')
            for t in (TABLES if a_[2] == 'all' else a_[2].split(','))
        )
        for r in o
    ]
    S = {}
    for r in R:
        S.setdefault((r[0], r[1], r[2], r[4], str(r[5]), str(r[6:])), []).append(r[3])
    for k, v in S.items():
        print(*k, '| fits', len(v), v[:9])
    print('done')
