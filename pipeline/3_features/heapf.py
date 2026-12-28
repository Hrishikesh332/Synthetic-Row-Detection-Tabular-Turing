"""Round numbers as features: every number column gets a mixture of lattices (all multiples of m raw steps, shifted by the commonest residue), weights by EM on the reference (R and likely-real test rows).
hp_{c} = log sum_m w_m * m * [value on lattice m]  (0 for a smooth column), plus the same for values that do not occur in the reference, and row totals.
SEM=1 WITHA=1 MISSOK=1 OLD=.. HP=hp_a python heapf.py KS WORKERS [TABLES]  -> {HP}/{table}_[f]{k}_a.pkl     same rows and order as dgen.py"""

from dgen import *
from tabturing.copies.grids import table_grids

HP = os.environ.get('HP', 'hp_a')
MS = [
    1,
    2,
    5,
    10,
    12,
    20,
    25,
    50,
    60,
    100,
    125,
    144,
    200,
    250,
    256,
    365,
    500,
    512,
    1000,
    1024,
    2000,
    2500,
    5000,
    10000,
    20000,
    50000,
    100000,
]


def lattice(k, kq):
    """k: grid numbers of the reference, kq: of the scored cells -> log mixture density relative to 'all grid points equally likely', chosen lattices"""
    rng = max(np.quantile(k, 0.95) - np.quantile(k, 0.05), 1)
    L = [(1, 0)]
    for m in MS[1:]:
        if m > rng / 3:
            break
        n = np.bincount(k % m, minlength=m)
        r = int(n.argmax())
        L.append((m, r))
    if len(L) == 1:
        return np.zeros(len(kq)), L
    B = np.stack([m * ((k % m) == r) for m, r in L], 1).astype(float)
    w = np.full(len(L), 1 / len(L))
    pr = np.r_[2.0, np.full(len(L) - 1, 0.2)]
    for _ in range(60):
        R = B * w
        R /= R.sum(1, keepdims=True)
        w = R.sum(0) + pr
        w /= w.sum()
    return np.log((np.stack([m * ((kq % m) == r) for m, r in L], 1) * w).sum(1)), L


def one2(t, k):
    f = f'{HP}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    X, isn, src, isref, nA, fe = raw_rows(t, k)
    G = table_grids(t)
    n = len(X)
    O = {}
    new = np.zeros(n)
    tot = np.zeros(n)
    lo = np.zeros(n)
    cnt = np.zeros(n)
    for j, c in enumerate(fe):
        if not isn[j]:
            continue
        g = G.get(c)
        if g is None or not np.isfinite(g[1]) or g[1] <= 0:
            O['hp_' + c] = np.zeros(n)
            continue
        kk = np.rint((X[:, j] - g[0]) / g[1]).astype(np.int64)
        v, _ = lattice(kk[isref], kk)
        u, ct = np.unique(kk[isref], return_counts=True)
        i = np.searchsorted(u, kk).clip(0, len(u) - 1)
        c_ = np.where(u[i] == kk, ct[i], 0) - isref.astype(int)
        un = c_ <= 0
        O['hp_' + c] = v
        tot += v
        new += np.where(un, v, 0)
        lo = np.minimum(lo, np.where(un, v, 0))
        cnt += un & (v < -0.7)
    O.update(hp_sum=tot, hp_new=new, hp_min=lo, hp_cnt=cnt)
    F = pd.DataFrame(O).astype(np.float32)
    pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src) if a != 'R'}, f + '.tmp')
    os.replace(f + '.tmp', f)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(HP, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]), batch_size=1)(
        delayed(one2)(t, k) for t in T for k in [int(x) for x in sys.argv[1].split(',')]
    )
    print('round numbers done', len(os.listdir(HP)), flush=True)
