"""Rows of the exact splits -> one file per table and split, {mechanism: rows}, shuffled, as the feature scripts read them (ROWSA).   python packx.py ROWSDIR OUTDIR "KS FULL;.." TABLES WORKERS"""

import sys, glob, pickle, zstandard
from common_i import *
from joblib import Parallel, delayed
from prod import halves

SRC = [
    'G1a',
    'G1b',
    'G2',
    'G3',
    'G4',
    'G5',
    'G6a',
    'G6c',
    'G7',
    'G8',
    'G9',
    'o_G3_tvr',
    'o_G4_n20',
    'o_G7_arf',
    'o_G8_bw3',
]


def mild(D, A, num, cat, t, rs):
    """half of the G8 rows moved part of the way (30-80 %) towards the fitted columns' own distribution (some labelled G8 rows are less distorted than the copies, mkg8s.py)"""
    from tabturing.copies.grids import table_grids, round_to_grid

    S = D.copy()
    n = len(D)
    for c in num:
        x = D[c].astype(float).values
        u = (np.argsort(np.argsort(x + rs.rand(n) * 1e-9)) + 0.5) / n
        a = np.sort(A[c].astype(float).values)
        q = np.interp(u, (np.arange(len(a)) + 0.5) / len(a), a)
        l = rs.uniform(0.3, 0.8)
        S[c] = (1 - l) * x + l * q
    S = round_to_grid(S, num, cat, table_grids(t))
    m = np.zeros(n, bool)
    m[rs.permutation(n)[: int(n * float(os.environ.get('MILD', '.5')))]] = True
    return pd.concat([D[~m], S[m]], ignore_index=True)


def one(t, k, full, rd, out):
    from tabturing.copies.grids import table_grids, round_to_grid

    kk = f'{"f" if full else ""}{k}'
    f = f'{out}/{t}_{kk}.pkl'
    old = {}
    if os.path.exists(f):
        if os.environ.get('ADD') != '1':
            return 0, []
        old = pickle.loads(zstandard.ZstdDecompressor().decompress(open(f, 'rb').read()))
    tr, te, fe, num, cat = load(t)
    D = dict(old)
    miss = []
    rs = np.random.RandomState(100 * int(t[1:]) + k + (5000 if full else 0))
    for m in SRC:
        g = sorted(
            glob.glob(f'{rd}/{m}_{t}_{kk}.parquet')
            + glob.glob(f'{rd}/{m}_{t}_{kk}_r*.parquet')
            + (glob.glob(f'{rd}/G7d_{t}_{kk}.parquet') if m == 'G7' else [])
        )
        if not g:
            miss.append(f'{m}_{t}_{kk}') if m not in old else None
            continue
        P = [pd.read_parquet(x) for x in g]
        if m == 'G9':
            P = [
                round_to_grid(p.assign(**{c: p[c].astype(str) for c in cat}), num, cat, table_grids(t))[fe]
                for p in P
            ]
        if m == 'G7' and len(P) == 2:
            P = [p.iloc[: len(p) // 2] for p in P]
        V = pd.concat(P, ignore_index=True)
        if m == 'G8' and num:
            V = mild(V, halves(t, k, full)[0], num, cat, t, rs)
        D[m] = V.sample(frac=1, random_state=k).reset_index(drop=True)
    b = zstandard.ZstdCompressor(9).compress(pickle.dumps(D))
    open(f + '.tmp', 'wb').write(b)
    os.replace(f + '.tmp', f)
    return 1, miss


if __name__ == '__main__':
    rd, out, parts, T, W = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    T = TABLES if T == 'all' else T.split(',')
    r = Parallel(int(W))(
        delayed(one)(t, int(k), p.split()[1] == '1', rd, out)
        for p in parts.split(';')
        for k in p.split()[0].split(',')
        for t in T
    )
    m = [x for _, q in r for x in q]
    print('packed', sum(a for a, _ in r), 'missing', len(m), m[:6])
