"""hidden-donor evidence at the very end: generators 1, 2 and 4 copy exact values of the hidden rows, so their rows share rare values with each other (hid2.py).  Computed from the final posterior (networks, trees, plain-value networks and detection trees together) instead of inside the assembly (post27.py run with HW=0).
python donfin.py D24RUN A24RUN COMPO TABLES      changes out/build21_{D24RUN}.pkl (weight HWD) and out/build21_{A24RUN}.pkl (weight HWA)      env HWD .75, HWA .5, KL0=1: labelled rows are no donors (only for checks on labelled rows)"""

import os, sys

a_ = sys.argv
sys.argv = ['x']
from joblib import Parallel, delayed
from common_i import *
from hid2 import cells_, exact_n

HWD, HWA = float(os.environ.get('HWD', 0.75)), float(os.environ.get('HWA', 0.5))
KL0 = os.environ.get('KL0') == '1'
RD = int(os.environ.get('RD', 3))


def hyb(ix, L, ia, La):
    B = pd.DataFrame(La, index=ia)
    B = B[~B.index.duplicated()].reindex(ix).values
    L = L - np.logaddexp.reduce(L, 1)[:, None]
    return np.column_stack(
        [
            L[:, 0],
            np.logaddexp.reduce(L[:, 1:], 1)[:, None] + B[:, 1:] - np.logaddexp.reduce(B[:, 1:], 1)[:, None],
        ]
    )


def donor(t, C, p, ix, rounds=RD):
    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real'][F].reset_index(drop=True)
    L = tr[tr.label != 'real']
    part = ix.get_level_values(0).values
    rid = ix.get_level_values(1).values
    q_ = np.where(part == 'test')[0]
    l_ = np.where(part == 'L')[0]
    T = pd.concat(
        [te.set_index('row_id').loc[rid[q_], F], L.set_index('row_id').loc[rid[l_], F]]
    ).reset_index(drop=True)
    kl = np.isin(L.set_index('row_id').label.reindex(rid[l_]).values.astype(str), ['G1', 'G2', 'G4']).astype(
        float
    ) * (0.0 if KL0 else 1.0)
    pr = np.maximum(p, 1e-6)
    B = np.zeros(len(C))
    jx = np.r_[q_, l_]
    for r in range(rounds):
        D = C[q_].copy()
        D[:, [1, 2, 4]] += HWD * B[q_][:, None]
        q = np.exp(D - D.max(1, keepdims=True)) * pr
        q /= q.sum(1, keepdims=True)
        b = np.minimum(
            cells_(
                T,
                R,
                F,
                num,
                cat,
                np.r_[q[:, [1, 2, 4]].sum(1), kl],
                np.r_[q[:, 0], np.zeros(len(l_))],
                exact_n(t),
                sibs=0,
            ).sum(1),
            5.0,
        )
        B = np.zeros(len(C))
        B[jx] = b
    return B


def one(t, d, a, k):
    ix, L = d[0], np.asarray(d[1], float)
    ia, La = a[0], np.asarray(a[1], float)
    m = (ix.get_level_values(0) == 'test').sum()
    p = np.maximum(np.r_[m - float(k['S']), np.asarray(k['n'], float)] / m, 1e-5)
    p /= p.sum()
    B = donor(t, hyb(ix, L, ia, La), p, ix)
    return t, B, pd.Series(B, index=ix)[~ix.duplicated()].reindex(ia).values


if __name__ == '__main__':
    fd, fa = (f'out/build21_{x}.pkl' for x in a_[1:3])
    D, A = dict(pd.read_pickle(fd)), dict(pd.read_pickle(fa))
    K = pd.read_pickle(f'out/compo3_{a_[3]}.pkl')
    T = a_[4].split(',')
    for t, B, Ba in Parallel(4)(delayed(one)(t, D[t], A[t], K[t]) for t in T):
        L = np.asarray(D[t][1], float).copy()
        L[:, [1, 2, 4]] += HWD * B[:, None]
        La = np.asarray(A[t][1], float).copy()
        La[:, [1, 2, 4]] += HWA * Ba[:, None]
        D[t] = (D[t][0], L, *D[t][2:6], B)
        A[t] = (A[t][0], La, *A[t][2:6], Ba)
    for f, X in ((fd, D), (fa, A)):
        os.path.islink(f) and os.unlink(f)
        pd.to_pickle(X, f)
    print('donor evidence at the end in', len(T), 'tables, HWD', HWD, 'HWA', HWA)
