"""Copies of the generators at scale, fitted on the A half of split k (k = 0,1,2,.. as in pool.parts; FULL=1: no held-out rows, files get an 'f' prefix on k).
python prod.py KS WORKERS MECHS TABLES     writes rows_i/{mech}_{table}_{k}.parquet"""

import sys, os, time, zlib, warnings

warnings.filterwarnings('ignore')
sys.path[:0] = ['.', '../work_g', '../work']
from common_i import *

FULL = os.environ.get('FULL') == '1'
N = int(os.environ.get('N', 1200))
OUT = os.environ.get('ROWS', 'rows_i')
_S = {}


def relatives(t, k, cols):
    """real rows of related tables written as complete rows of t (sibctx.py): all released ones, and test rows of the relatives above a cut on P(real) that is drawn per split"""
    if t not in _S:
        _S[t] = pd.read_pickle(f'out/sctx/{t}.pkl')
    S = _S[t]
    q = S[(S._p.values >= 0.999) | (S._p.values > 0.6 + 0.25 * np.random.RandomState(31 + int(k)).rand())]
    return q.assign(label='real', row_id='v')[cols]


def halves(t, k, full=FULL):
    """(A, R, H); REFS < 1 (tests only): the reference is cut to this share of its rows"""
    A, R, H = halves_(t, k, full)
    q = float(os.environ.get('REFS', 1))
    if os.environ.get('SREF') == '1' and os.path.exists(f'out/sctx/{t}.pkl'):
        R = pd.concat([R, relatives(t, k, list(R.columns))], ignore_index=True)
    if q < 1:
        R = R.iloc[
            np.sort(
                np.random.RandomState(
                    4400
                    + 13 * k
                    + int(t[1:])
                    + (700000 if full else 0)
                    + 1000003 * int(os.environ.get('REFD', 0))
                ).permutation(len(R))[: int(round(q * len(R)))]
            )
        ].reset_index(drop=True)
    if os.environ.get('ORAC') == '1':
        return R, A, H
    return A, R, H


def semp(t, k):
    """P(real) of the test rows and the range of the cut for split k: the first selection (SEMP, SEMC) for the older splits; from 28 Dec on the posterior of sub_v27e (out/preal_v27e2.pkl), which lets fewer synthetic rows in and leaves out fewer real ones: scoring passes f84-f99, fits f260-f299 and f220-f259 of the tables that did not have them yet"""
    f = os.environ['SEMP']
    c = os.environ.get('SEMC', '.6:.85')
    if f.endswith('preal_w2.pkl') and (
        84 <= k < 100
        or 1401 <= k < 1600
        or 200 <= k < 220
        or 260 <= k < 300
        or 220 <= k < 260
        and t not in ('T06', 'T23', 'T36', 'T27')
        and not (t in ('T17', 'T14') and k < 229)
    ):
        f = os.environ.get('SEMPN', 'out/preal_v27e2.pkl')
        c = os.environ.get('SEMCN', '.5:.8')
    x = np.asarray(pd.read_pickle(f)[t])
    x = x / 1e4 if x.dtype.kind == 'i' else x
    return x if f == os.environ['SEMP'] else np.round(x, 4), *[float(v) for v in c.split(':')]


def sem_cut(t, k):
    """likely-real test rows of split k (= semi.sem_mask with FULL=1, whatever the caller's setting)"""
    p, lo, hi = semp(t, k)
    return p > lo + (hi - lo) * np.random.RandomState(9000 + 17 * k + int(t[1:]) + 500000).rand()


def half(t, n):
    """two random halves of the test rows (the folds 0, 2 and 1, 3 of fin3.py and dtree.py)"""
    return np.random.RandomState(77 + int(t[1:])).permutation(n) % 2


def halved(t, k):
    """splits whose test donors come from one half only (never from half k%2): detectors trained on them may score the rows of half k%2, none of which was a donor; made from 28 Dec 00:00 UTC on"""
    return (
        200 <= k < 220
        or 260 <= k < 300
        or 220 <= k < 260
        and t not in ('T06', 'T23', 'T36', 'T27', 'T17', 'T14', 'T30')
    )


def pool_A(t, k):
    """splits 200-299: positions of the fit rows among the released real rows and among the test rows"""
    tr, te = load(t)[:2]
    nD = int((tr.label == 'real').sum())
    T = np.where(sem_cut(t, k))[0]
    T = T[half(t, len(te))[T] != k % 2] if halved(t, k) else T
    n = hid_n(t, k, True)
    p = np.random.RandomState(95001 + 1000 * k + int(t[1:])).permutation(nD + len(T))[:n]
    return np.sort(p[p < nD]), np.sort(T[p[p >= nD] - nD])


def halves_(t, k, full=FULL):
    """(A, R, H): fit rows, reference rows, held-out rows."""
    if 100 <= k < 200:
        from poolsplit import split

        return split(t, k)
    if 10 <= k < 14:
        import virt

        A, S = virt.chunk(t, k - 10)
        S = S.iloc[:0] if os.environ.get('VOWN') == '1' else S
        tr = pd.read_csv(ROOT / f'train/{t}.csv')
        D = tr[tr.label == 'real'].reset_index(drop=True)
        f = lambda X: X.assign(label='real', row_id='v')[list(D.columns)]
        S = virt.plus(t, k, S) if os.environ.get('VREF') == '1' else S
        return f(A), pd.concat([D, f(S)], ignore_index=True), D.iloc[:0]
    if full and 80 <= k < 100:
        tr = pd.read_csv(ROOT / f'train/{t}.csv')
        D = tr[tr.label == 'real'].reset_index(drop=True)
        p = np.random.RandomState(90001 + 1000 * k + int(t[1:])).permutation(len(D))
        A, R = D.iloc[np.sort(p[:12])].reset_index(drop=True), D.iloc[np.sort(p[12:])].reset_index(drop=True)
        if os.environ.get('VREF') == '1':
            import virt

            if t in virt.SRC:
                R = pd.concat(
                    [R, virt.plus(t, k, virt.rows(t)[0]).assign(label='real', row_id='v')[list(D.columns)]],
                    ignore_index=True,
                )
        return A, R, D.iloc[:0]
    if full and (640 <= k < 700 or 1800 <= k < 1900):
        ho = k < 700
        s_ = k - (640 if ho else 1800)
        B_ = os.environ.get('TIBASE', 'big/tibase') + f'/{t}{"ho" if ho else ""}_{s_}'
        tr = load(t)[0]
        D = tr[tr.label == 'real'].reset_index(drop=True)
        U = halves_(t, 519, True)[1].reset_index(drop=True) if ho else D
        A = pd.read_parquet(B_ + '.parquet').assign(label='real', row_id='v')[list(D.columns)]
        R = U.drop(index=np.load(B_ + '.npy')).reset_index(drop=True)
        if os.environ.get('VREF') == '1' and not ho:
            import virt

            if t in virt.SRC:
                R = pd.concat(
                    [R, virt.plus(t, k, virt.rows(t)[0]).assign(label='real', row_id='v')[list(D.columns)]],
                    ignore_index=True,
                )
        return A, R, D.iloc[:0]
    if full and 500 <= k < 700:
        g, j = divmod(k - 500, 20) if k < 600 else (0, 0)
        lo_, hi_ = [float(x) for x in os.environ.get('SEMC', '.6:.85').split(':')]
        sem_mask = (
            lambda t_, k_: pd.read_pickle(os.environ['SEMP'])[t_]
            > lo_ + (hi_ - lo_) * np.random.RandomState(9000 + 17 * k_ + int(t_[1:]) + 500000).rand()
        )
        tr, te = load(t)[:2]
        D = tr[tr.label == 'real'].reset_index(drop=True)
        i = int(t[1:])
        n = hid_n(t, 500 + 20 * g, full)
        p = np.random.RandomState(77001 + 1000 * g + i).permutation(len(D))
        v = int(round(0.1 * len(D)))
        E, V, P = (
            D.iloc[np.sort(p[:n])],
            D.iloc[np.sort(p[n : n + v])].reset_index(drop=True),
            D.iloc[np.sort(p[n + v :])],
        )
        S = te[sem_mask(t, 500 + 20 * g)].assign(label='real')[list(D.columns)]
        P = pd.concat([P, S], ignore_index=True)
        if j == 19:
            return E.reset_index(drop=True), P, V
        if 620 <= k < 640:
            Z = pd.concat([E, V], ignore_index=True)
            q = np.random.RandomState(99001 + 1000 * k + i).permutation(len(Z))
            return (
                Z.iloc[np.sort(q[:n])].reset_index(drop=True),
                P,
                Z.iloc[np.sort(q[n:])].reset_index(drop=True),
            )
        Q = P if j < 9 else pd.concat([P, E, V], ignore_index=True)
        q = np.random.RandomState(88001 + 1000 * k + i).permutation(len(Q))
        return (
            Q.iloc[np.sort(q[:n])].reset_index(drop=True),
            Q.iloc[np.sort(q[n : n + len(P) - n])].reset_index(drop=True),
            D.iloc[:0],
        )
    if full and 700 <= k < 900:
        A, R, H = halves_(t, k - 200, True)
        m = min(len(A), len(halves_(t, 500, True)[1]))
        q = np.random.RandomState(66001 + 1000 * k + int(t[1:])).permutation(len(R))
        return R.iloc[np.sort(q[:m])].reset_index(drop=True), A, R.iloc[:0]
    if full and 900 <= k < 1000:
        b = k - 900
        i = int(t[1:])
        tr, te = load(t)[:2]
        D = tr[tr.label == 'real'].reset_index(drop=True)
        keep_ = os.environ.pop('XV', None), os.environ.pop('VREF', None)
        try:
            A, _, H = halves_(t, b, b >= 10)
        finally:
            for a_, v_ in zip(('XV', 'VREF'), keep_):
                if v_ is not None:
                    os.environ[a_] = v_
        if b < 10:
            lo, hi = [float(x) for x in os.environ.get('SEMC', '.6:.85').split(':')]
            s = (
                pd.read_pickle(os.environ['SEMP'])[t]
                > lo + (hi - lo) * np.random.RandomState(9000 + 17 * b + i).rand()
            )
        else:
            from semi import held

            s = sem_cut(t, b) & ~held(t, b, True)
        P = pd.concat(
            [D[~D.row_id.isin(set(A.row_id) | set(H.row_id))], te[s].assign(label='real')[list(D.columns)]],
            ignore_index=True,
        )
        n = min(hid_n(t, b, b >= 10), len(P))
        q = np.random.RandomState(66001 + 1000 * k + i).permutation(len(P))
        return P.iloc[np.sort(q[:n])].reset_index(drop=True), A, D.iloc[:0]
    if full and (200 <= k < 300 or 1401 <= k < 1600):
        tr, te = load(t)[:2]
        D = tr[tr.label == 'real'].reset_index(drop=True)
        a, b = pool_A(t, k)
        R = D.drop(index=a).reset_index(drop=True)
        if os.environ.get('VREF') == '1':
            import virt

            if t in virt.SRC:
                R = pd.concat(
                    [R, virt.plus(t, k, virt.rows(t)[0]).assign(label='real', row_id='v')[list(D.columns)]],
                    ignore_index=True,
                )
        return (
            pd.concat([D.iloc[a], te.iloc[b].assign(label='real')[list(D.columns)]], ignore_index=True),
            R,
            D.iloc[:0],
        )
    if full and (30 <= k < 70 or 300 <= k < 500 or 1000 <= k < 2000):
        tr = pd.read_csv(ROOT / f'train/{t}.csv')
        D = tr[tr.label == 'real'].reset_index(drop=True)
        p = np.random.RandomState(90001 + 1000 * k + int(t[1:])).permutation(len(D))
        n = hid_n(t, k, full)
        A, R = D.iloc[np.sort(p[:n])].reset_index(drop=True), D.iloc[np.sort(p[n:])].reset_index(drop=True)
        vi = np.zeros(0, int)
        f = lambda X: X.assign(label='real', row_id='v')[list(D.columns)]
        if os.environ.get('XV') == '1':
            import xrows

            if t in xrows.XN:
                v, vi, _ = xrows.extra(t, k, xrows.XN[t])
                A = pd.concat([A, f(v['rows'].iloc[vi])], ignore_index=True)
        if os.environ.get('VREF') == '1':
            import virt

            if t in virt.SRC:
                S = virt.rows(t)[0]
                m = np.ones(len(S), bool)
                m[vi] = False
                R = pd.concat([R, f(virt.plus(t, k, S[m]))], ignore_index=True)
        return A, R, D.iloc[:0]
    tr = pd.read_csv(ROOT / f'train/{t}.csv')
    D = tr[tr.label == 'real'].reset_index(drop=True)
    i = int(t[1:])
    h = np.zeros(len(D), bool) if full else np.random.RandomState(i).rand(len(D)) < 0.2
    H = D[h].reset_index(drop=True)
    D = D[~h].reset_index(drop=True)
    a = np.random.RandomState(7919 * (k // 2 + 1) + i).rand(len(D)) < 0.5
    a = ~a if k % 2 else a
    R = D[~a].reset_index(drop=True)
    if os.environ.get('VREF') == '1':
        import virt

        if t in virt.SRC:
            R = pd.concat(
                [R, virt.plus(t, k, virt.rows(t)[0]).assign(label='real', row_id='v')[list(D.columns)]],
                ignore_index=True,
            )
        elif os.path.exists(f'out/pool/{t}.pkl'):
            from poolsplit import pool
            from semi import sem_mask

            _, S_, _l, T_ = pool(t)
            R = pd.concat(
                [R, S_[list(D.columns)]] + [x[sem_mask(u, k) & ok][list(D.columns)] for u, x, ok in T_],
                ignore_index=True,
            )
    if os.environ.get('XREF') == '1':
        return D[a].reset_index(drop=True), D.copy(), H
    return D[a].reset_index(drop=True), R, H


EX = os.environ.get('EXACT') == '1'


def hid_n(t, k, full):
    """size of the hidden fit set (N/4; where several N fit the rounding of the scaled columns, one of them is drawn per split)"""
    f = next(
        p
        for p in (
            'out/ntab.pkl',
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out/ntab.pkl'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ntab.pkl'),
        )
        if os.path.exists(p)
    )
    c, _, w = pd.read_pickle(f)[t]
    rs = np.random.RandomState(zlib.crc32(f'exact|{t}|{k}|{full}'.encode()) % 2**31)
    w = np.asarray(w, float)
    return int(round(float(np.asarray(c, float)[rs.choice(len(w), p=w / w.sum())]) / 4))


def fitset(t, k, full=FULL):
    """(A, R, H, h): with EXACT=1 the fit rows have the exact size h = N/4 of the hidden fit set (out/ntab.pkl, read off the rounding of the scaled columns): drawn from the A half and the held-out rows; the reference R stays the same.
    Where A (full-data splits) is smaller than h, all of A is used and the leaf sizes / neighbour numbers are scaled by len(A)/h.
    """
    A, R, H = halves(t, k, full)
    if not EX:
        return A, R, H, None
    h = hid_n(t, k, full)
    rs = np.random.RandomState(zlib.crc32(f'exactrows|{t}|{k}|{full}'.encode()) % 2**31)
    P = pd.concat([A, H], ignore_index=True) if len(H) else A
    return (P.iloc[rs.permutation(len(P))[:h]] if len(P) > h else P).reset_index(drop=True), R, H, h


def keep_in_range(S, A, num, n, rs):
    """whole rows with a numeric cell outside the fitted range are rejected; if too few are left, the rest get single cells redrawn"""
    if not num:
        return S.iloc[:n].reset_index(drop=True)
    lo, hi = A[num].min().values, A[num].max().values
    V = S[num].values
    bad = (V < lo - 1e-9) | (V > hi + 1e-9)
    ok = ~bad.any(1)
    G = S[ok].iloc[:n]
    if len(G) < n:
        C = S[~ok].copy()
        cb = bad[~ok]
        best = np.argsort(cb.sum(1), kind='stable')
        C = C.iloc[best]
        cb = cb[best]
        for j, c in enumerate(num):
            w = np.where(cb[:, j])[0]
            good = S[c].values[~bad[:, j]]
            v = C[c].values.astype(float).copy()
            v[w] = (
                good[rs.randint(0, len(good), len(w))]
                if len(good)
                else A[c].values[rs.randint(0, len(A), len(w))]
            )
            C[c] = v
        G = pd.concat([G, C.iloc[: n - len(G)]])
    return G.sample(frac=1, random_state=int(rs.randint(1 << 30))).reset_index(drop=True)


NFIT = {a: int(b) for a, b in (x.split(':') for x in os.environ.get('NFIT', '').split(',') if x)}
G3S = dict(T08=900, T20=2700)


def g3_steps(t, n, r, hx=None):
    """300 epochs; batches per epoch from the size of the hidden fit set: .63 n rounded down or .5 n rounded up fit the labelled rows equally well; where they differ, the fits r = 0, 1, 2 cover both and the middle"""
    lo, hi = (
        (max(int(hx) // 500, 1), max(int(np.ceil(hx / 500)), 1))
        if hx
        else (max(int(0.63 * n) // 500, 1), max(int(np.ceil(0.5 * n / 500)), 1))
    )
    return G3S.get(t, 300 * (lo, hi, (lo + hi) / 2)[r % 3])


def make(m, t, k, r=0, N=N):
    from tabturing.copies.grids import table_grids, round_to_grid
    from rare import split_rare, merge_rare
    import torch

    torch.set_num_threads(1)
    tr, te, feats, num, cat = load(t)
    A, R, H, hx = fitset(t, k)
    nf = hx or 0.63 * (tr.label == 'real').sum()
    rs = np.random.RandomState(zlib.crc32((f'{t}|{m}|{k}|{FULL}' + (f'|{r}' if r else '')).encode()) % 2**31)
    A = A[feats].copy()
    for c in cat:
        A[c] = A[c].astype(str)
    extra = {}
    sc = min(len(A) / nf, 1.0)
    lf = lambda v, lo=2: max(int(round(v * sc)), lo)
    if m[:2] in ('G3', 'G6', 'G8'):
        B = split_rare(A, cat, rs)
    if m.startswith('o_'):
        from tabturing.copies.copy_sets import MECHANISMS
        from tabturing.copies.mechanisms import blow_up

        q = m[2:]
        dd = f'{OUT}/o_G6_dd8k_{t}_{"f" if FULL else ""}{k}.parquet'
        S = (
            blow_up(
                pd.read_parquet(dd) if os.path.exists(dd) else MECHANISMS['G6_dd8k'](A, num, cat, N, rs),
                A,
                num,
                cat,
                rs,
            )
            if q == 'G6_bl'
            else MECHANISMS[q](A, num, cat, N, rs)
        )
        return round_to_grid(S, num, cat, table_grids(t))[feats].reset_index(drop=True)
    if m == 'G1a':
        from seqs import seq

        S = seq(A, num, cat, N, rs, order='rand', smc=0.2, **(dict(leaf=lf(5)) if EX else {}))
    elif m == 'G1b':
        from seqs import seq

        S = seq(A, num, cat, N, rs, trees=10, mfn=1.0, **(dict(leaf=lf(5)) if EX else {}))
    elif m in ('G1p', 'G1q'):
        from seqz import pmm2

        nf_ = int(os.environ.get('G1F', '6'))
        q = int(np.ceil(N / nf_))
        S = (
            pd.concat(
                [
                    pmm2(
                        A,
                        num,
                        cat,
                        q,
                        rs,
                        model=(
                            'rf',
                            int(rs.choice([10, 20, 30])),
                            lf(int(rs.choice([10, 14, 20]))),
                            1.0,
                            'sqrt',
                        ),
                        k=int(rs.choice([5, 10])),
                    )
                    for _ in range(nf_)
                ],
                ignore_index=True,
            )[feats]
            .sample(frac=1, random_state=1)
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m in ('G1x', 'G1y'):
        from g1alt import fc

        nf_ = int(os.environ.get('G1F', '4'))
        q = int(np.ceil(N / nf_))
        S = (
            pd.concat(
                [
                    fc(
                        A,
                        num,
                        cat,
                        q,
                        rs,
                        noise='leaf',
                        trees=int(rs.choice([10, 20, 30])),
                        leaf=lf(int(rs.choice([5, 8, 8, 12]))),
                        cl=lf(int(rs.choice([10, 14, 14, 20]))),
                        m=float(rs.choice([1.0, 1.0, 0.6])),
                        enc=str(rs.choice(['onehot', 'code'])),
                        bag=bool(rs.rand() < 0.7),
                    )
                    for _ in range(nf_)
                ],
                ignore_index=True,
            )[feats]
            .sample(frac=1, random_state=1)
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m in ('G1n', 'G1m'):
        from seqz import pmm2

        nf_ = int(os.environ.get('G1F', '3'))
        q = int(np.ceil(N / nf_))
        S = (
            pd.concat(
                [
                    pmm2(
                        A,
                        num,
                        cat,
                        q,
                        rs,
                        model=(
                            'rf',
                            20,
                            lf(int(rs.choice([10, 12, 14]))),
                            float(rs.choice([1.0, 1.0, 0.7])),
                            'sqrt',
                        ),
                        k=int(rs.choice([5, 10])),
                        enc=str(rs.choice(['onehot', 'code'])),
                    )
                    for _ in range(nf_)
                ],
                ignore_index=True,
            )[feats]
            .sample(frac=1, random_state=1)
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m in ('G1k', 'G1l', 'G4k'):
        od = pd.read_pickle(os.environ['ORDF'])[t]['G4' if m == 'G4k' else 'G1']
        AO = A[[feats[i] for i in od]]
        if m == 'G4k':
            from seqs import seq

            q = int(np.ceil(N / 8))
            S = (
                pd.concat(
                    [
                        seq(AO, num, cat, q, rs, leaf=lf(20) if EX else 20, enc='onehot', order='nat')
                        for _ in range(8)
                    ],
                    ignore_index=True,
                )[feats]
                .sample(frac=1, random_state=1)
                .iloc[:N]
                .reset_index(drop=True)
            )
        else:
            from seqz import pmm2

            nf_ = int(os.environ.get('G1F', '3'))
            q = int(np.ceil(N / nf_))
            S = (
                pd.concat(
                    [
                        pmm2(
                            AO,
                            num,
                            cat,
                            q,
                            rs,
                            model=(
                                'rf',
                                20,
                                lf(int(rs.choice([10, 12, 14]))),
                                float(rs.choice([1.0, 1.0, 0.7])),
                                'sqrt',
                            ),
                            k=int(rs.choice([5, 10])),
                            enc=str(rs.choice(['onehot', 'code'])),
                            order='file',
                        )
                        for _ in range(nf_)
                    ],
                    ignore_index=True,
                )[feats]
                .sample(frac=1, random_state=1)
                .iloc[:N]
                .reset_index(drop=True)
            )
    elif m == 'G1z':
        from g1pert import pert

        q = int(np.ceil(N / 4))
        S = (
            pd.concat(
                [
                    pert(
                        A,
                        num,
                        cat,
                        q,
                        rs,
                        w=float(rs.choice([0.045, 0.045, 0.05])),
                        shape='g',
                        eps=float(rs.choice([0.17, 0.2, 0.2, 0.23])),
                    )
                    for _ in range(4)
                ],
                ignore_index=True,
            )[feats]
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m == 'G1c':
        from seqx import seq2

        S = seq2(
            A,
            num,
            cat,
            N,
            rs,
            nk=dict(trees=1, leaf=5, mf=None),
            smc=0.2,
            win=(0.02, 0.03)[k % 2],
            order='rand',
        )
    elif m == 'G1d':
        from seqs import seq
        from seqy import corrupt

        S = pd.concat(
            [seq(A, num, cat, N // 2, rs, order='rand'), seq(A, num, cat, N - N // 2, rs)], ignore_index=True
        )[feats]
        S = corrupt(S, A, rs, 1.0).sample(frac=1, random_state=1).reset_index(drop=True)
    elif m == 'G1e':
        from seqy import gibbs, corrupt

        S = corrupt(gibbs(A[feats], num, cat, N, rs, start='row')[feats], A, rs, 1.0)
    elif m == 'G4d':
        from seqs import seq

        q = int(np.ceil(N / 4))
        S = (
            pd.concat(
                [seq(A, num, cat, q, rs, leaf=20, enc='onehot', order='rand') for _ in range(3)]
                + [seq(A, num, cat, q, rs, leaf=20)],
                ignore_index=True,
            )[feats]
            .sample(frac=1, random_state=1)
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m == 'G4e':
        from seqs import seq

        q = int(np.ceil(N / 8))
        S = (
            pd.concat(
                [
                    seq(A, num, cat, q, rs, leaf=lf(20) if EX else 20, enc='onehot', order='rand')
                    for _ in range(8)
                ],
                ignore_index=True,
            )[feats]
            .sample(frac=1, random_state=1)
            .iloc[:N]
            .reset_index(drop=True)
        )
    elif m == 'G7d':
        from arfx import arfx

        S = arfx(A, num, cat, N, rs, leaf=5, trees=30, iters=10, rule='prev', drop1=True)[feats]
    elif m == 'G1as':
        from seqs import seq

        S = seq(A, num, cat, N, rs, order='rand', smc=0.2, leaf=lf(5))
    elif m == 'G1bs':
        from seqs import seq

        S = seq(A, num, cat, N, rs, trees=10, mfn=1.0, leaf=lf(5))
    elif m == 'G2':
        from tabturing.copies.g2_split import glue

        ranked, fs = pd.read_pickle(os.environ.get('VOTES', 'vote2.pkl'))[t]
        v = np.array([x[1] for x in ranked])
        p = np.exp((v - v.max()) / 3)
        p /= p.sum()
        out = []
        for i in rs.choice(len(ranked), 24, p=p):
            out.append(glue(A, fs, np.array(ranked[i][0]), N // 24 + 1, rs))
        S = pd.concat(out).sample(frac=1, random_state=1).iloc[:N].reset_index(drop=True)
    elif m == 'G2r':
        fs, C = pd.read_pickle(f'out/g2r/{t}.pkl')
        s = rs.randint(0, len(C), N)
        a_, b_ = rs.randint(0, len(A), N), rs.randint(0, len(A), N)
        S = pd.DataFrame({c: np.where(C[s, j], A[c].values[a_], A[c].values[b_]) for j, c in enumerate(fs)})
        extra['_s'] = s
    elif m == 'G3':
        from tabturing.reference.generators import _tvae

        S = _tvae(
            B,
            num,
            cat,
            N * 4,
            int(rs.randint(1 << 30)),
            False,
            int(round(g3_steps(t, int((tr.label == 'real').sum()), r, hx) / np.ceil(len(B) / 500))),
            1.0,
            False,
            'cpu',
        )
        S = keep_in_range(S, B, num, N, rs)
    elif m == 'G3L':
        from tvlib import tvae

        S = tvae(B, num, cat, N * 4, int(rs.randint(1 << 30)))
        S = keep_in_range(S, B, num, N, rs)
    elif m == 'G4':
        from seqs import seq

        S = seq(A, num, cat, N, rs, leaf=20, leafc=5)
    elif m == 'G4s':
        from seqs import seq

        S = seq(A, num, cat, N, rs, leaf=lf(20), leafc=lf(5))
    elif m == 'G5s':
        from sm import sm

        S = pd.concat(
            [
                sm(A, num, cat, N // 2, rs, k=lf(5)),
                sm(A, num, cat, N - N // 2, rs, k=lf(5), catmode='mode', catw='nc', scale='raw'),
            ],
            ignore_index=True,
        )
    elif m == 'G5':
        from sm import sm

        if EX:
            q = int(np.ceil(N / 3))
            kw = dict(k=lf(5))
            S = (
                pd.concat(
                    [
                        sm(A, num, cat, q, rs, catmode='rand', catw='nc', scale='raw', **kw),
                        sm(A, num, cat, q, rs, catmode='lam', catw='nc', scale='raw', **kw),
                        sm(A, num, cat, q, rs, catmode='rand', **kw),
                    ],
                    ignore_index=True,
                )
                .sample(frac=1, random_state=1)
                .iloc[:N]
                .reset_index(drop=True)
            )
        else:
            S = pd.concat(
                [
                    sm(A, num, cat, N // 2, rs),
                    sm(A, num, cat, N - N // 2, rs, catmode='mode', catw='nc', scale='raw'),
                ],
                ignore_index=True,
            )
    elif m == 'G6a':
        from ddpm3 import ddpm

        S = ddpm(B, num, cat, int(os.environ.get('N6', 800)), rs, T=100, epochs=3000)
        extra['blown'] = S.attrs['blown']
        S.attrs = {}
    elif m == 'G6c':
        from ddpm3 import ddpm

        for kw in (
            dict(sched='lin', epochs=3000),
            dict(sched='lin', epochs=2000, lib=False, mw=1),
            dict(sched='lin', epochs=2000, lib=False, catmode='gauss'),
        ):
            S = ddpm(B, num, cat, int(os.environ.get('N6', 800)), rs, **kw)
            if S.attrs['blown'].mean() < 0.5:
                break
        extra['blown'] = S.attrs['blown']
        S.attrs = {}
    elif m in ('G7', 'G7s'):
        from tabturing.copies.mechanisms import random_forest_density as arf

        S = arf(A, num, cat, N, rs, leaf=10 if m == 'G7' and not EX else lf(10))
        for c in num:
            S[c] = S[c].clip(A[c].min(), A[c].max())
    elif m == 'G8L':
        import ctg1

        S = ctg1.ctgan(B, num, cat, N * 4, rs, clip=False, steps=300 * max(int(nf) // 500, 1), conds='log')
        S = keep_in_range(S, B, num, N, rs)
    elif m == 'G8':
        import ctg1

        S = ctg1.ctgan(B, num, cat, N * 4, rs, clip=False, steps=300 * max(int(nf) // 500, 1))
        S = keep_in_range(S, B, num, N, rs)
    elif m == 'G8N':
        from ctg2 import g8n

        S = (
            g8n(B, num, cat, N, rs, nf, int(os.environ.get('G8TR', '1')))
            .sample(frac=1, random_state=1)
            .reset_index(drop=True)
        )
    S = round_to_grid(merge_rare(S, cat), num, cat, table_grids(t))[feats]
    for a, v in extra.items():
        S[a] = v
    return S


def path(m, t, k):
    return f'{OUT}/{m}_{t}_{"f" if FULL else ""}{k}.parquet'


def job(m, t, k):
    f = path(m, t, k)
    if os.path.exists(f):
        return 0
    t0 = time.time()
    nf = NFIT.get(m, 1)
    try:
        S = (
            make(m, t, k)
            if nf == 1
            else pd.concat([make(m, t, k, r, int(np.ceil(N / nf))) for r in range(nf)], ignore_index=True)
            .sample(frac=1, random_state=1)
            .reset_index(drop=True)
        )
    except Exception as e:
        print('FAIL', m, t, k, repr(e)[:300], flush=True)
        return -1
    S.to_parquet(f + '.tmp', index=False)
    os.replace(f + '.tmp', f)
    print(m, t, k, len(S), f'{time.time()-t0:.0f}s', flush=True)
    return time.time() - t0


if __name__ == '__main__':
    from joblib import Parallel, delayed

    ks = [int(x) for x in sys.argv[1].split(',')]
    W = int(sys.argv[2])
    M = sys.argv[3].split(',')
    T = sys.argv[4].split(',') if len(sys.argv) > 4 else TABLES
    t0 = time.time()
    r = Parallel(W)(delayed(job)(m, t, k) for k in ks for m in M for t in T)
    print('all done %.0fs, cpu %.0fs' % (time.time() - t0, sum(x for x in r if x and x > 0)))
