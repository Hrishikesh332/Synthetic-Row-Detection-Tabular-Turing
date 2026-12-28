"""check: recompute the table size candidates stored in out/ntab.pkl (same steps as compo3.n_table, without reading the stored file) and compare.   python out/ntab_check.py"""

import sys

sys.path.insert(0, '.')
from nexact import *
from joblib import Parallel, delayed


def fresh(t):
    C = cands(t)
    nr = int((load(t)[0].label == 'real').sum())
    te = len(load(t)[1])
    N = np.arange(int(nr / 0.565), int(nr / 0.385))
    S = nr + te - 0.75 * N
    ok = (S / te > 0.145) & (S / te < 0.305) & ((te - S) / N > 0.19) & ((te - S) / N < 0.36)
    N, S = N[ok], S[ok]
    LL = np.zeros(len(N))
    for c, s, fr, err, es, rs, sh, miss in C:
        if miss > 0 or sh < 0.7:
            continue
        e = 1.15 * err + 1e-10
        d = np.abs(N * fr - np.round(N * fr)) / N
        LL += np.log(0.97 * np.exp(-0.5 * (d / e) ** 2) / (e * 2.507) / N + 0.03)
    w = np.exp(LL - LL.max())
    w /= w.sum()
    return N, S, w


if __name__ == '__main__':
    O = pd.read_pickle('out/ntab.pkl')
    R = dict(zip(TABLES, Parallel(4)(delayed(fresh)(t) for t in TABLES)))
    same = 0
    worst = 0.0
    for t in TABLES:
        a, b = O[t], R[t]
        eq = (
            len(a[0]) == len(b[0])
            and np.array_equal(np.asarray(a[0]), np.asarray(b[0]))
            and np.array_equal(np.asarray(a[1]), np.asarray(b[1]))
        )
        dw = float(np.abs(np.asarray(a[2], float) - np.asarray(b[2], float)).max()) if eq else np.inf
        worst = max(worst, dw)
        same += int(eq and dw == 0)
        if not (eq and dw < 1e-12):
            print(t, 'differs: candidates equal', eq, 'largest weight difference', dw)
    print('tables', len(TABLES), '| identical', same, '| largest weight difference', worst)
