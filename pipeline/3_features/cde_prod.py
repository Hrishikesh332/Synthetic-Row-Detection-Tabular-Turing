"""TabICL plausibility features for the real tables: reference rows, pool rows (test, H, L) and copies of split k.
python cde_prod.py TABLES KS TAG MECHS [MODES] [ROWS]   writes cde_i/{table}_{k}_{TAG}.pkl = {name: float32 frame}; MECHS may contain 'pool' (R + test + H + L)"""

import sys, os, time, glob
from common_i import *
from prod import halves, FULL
from cde import cde

SC = './store/'
OUT = os.environ.get('CDE', 'cde_i')
os.makedirs(OUT, exist_ok=True)
RD = os.environ.get('ROWS', 'rows_i')
from functools import lru_cache


@lru_cache(2)
def store(f):
    return pd.read_pickle(f)


def rows(m, t, k, cat):
    from snapg import snap

    return snap(rows_(m, t, k, cat), t)


def rows_(m, t, k, cat):
    if os.environ.get('ONLYM') and m not in os.environ['ONLYM'].split(','):
        return None
    if os.environ.get('ROWSA'):
        f = f"{os.environ['ROWSA']}/{t}_{'f' if FULL else ''}{k}.pkl"
        v = store(f).get(m) if os.path.exists(f) else None
        return None if v is None else v.copy()
    if FULL and os.environ.get('ROWSM'):
        f = f"{os.environ['ROWSM']}/{m}_{t}_f{k}.parquet"
        return pd.read_parquet(f) if os.path.exists(f) else None
    if FULL and m != 'G9':
        f = f'rows_f/{m}_{t}_f{k}.parquet'
        return (
            pd.read_parquet(f).sample(frac=1, random_state=0).reset_index(drop=True)
            if os.path.exists(f)
            else None
        )
    if m.startswith('o_'):
        sp = ('0', '0f', '1', '1f')[k]
        b = '../work_g/rows/'
        f = [
            x
            for x in (f'{b}s7_{t}_{m[2:]}_{sp}_r0.csv.gz', f'{b}s2_{t}_{m[2:]}_{sp}.csv')
            if os.path.exists(x)
        ]
        if os.environ.get('OLDR2') == '1' and os.path.exists(f'{b}s7_{t}_{m[2:]}_{sp}_r1.csv.gz'):
            return (
                pd.concat(
                    [
                        pd.read_csv(x, dtype={c: str for c in cat})
                        for x in (f[0], f'{b}s7_{t}_{m[2:]}_{sp}_r1.csv.gz')
                    ]
                )
                .sample(frac=1, random_state=0)
                .reset_index(drop=True)
            )
        return (
            pd.read_csv(f[0], dtype={c: str for c in cat})
            .sample(frac=1, random_state=0)
            .reset_index(drop=True)
            if f
            else None
        )
    if m == 'G9':
        f = glob.glob(f'{SC}{"kfull" if FULL else "kout"}_argn*/out/G9_argn_{t}_{k}.csv.gz')
        if not f:
            return None
        from tabturing.copies.grids import table_grids, round_to_grid

        D = pd.read_csv(f[0], dtype={c: str for c in cat})
        return round_to_grid(D, [c for c in D if c not in cat], cat, table_grids(t))
    f = f'{"rows_g3" if m=="G3" else RD}/{m}_{t}_{"f" if FULL else ""}{k}.parquet'
    return pd.read_parquet(f) if os.path.exists(f) else None


if __name__ == '__main__':
    SEM = os.environ.get('SEM') == '1'
    T, KS, TAG, M = (
        sys.argv[1].split(','),
        [int(x) for x in sys.argv[2].split(',')],
        sys.argv[3],
        sys.argv[4].split(','),
    )
    modes = (sys.argv[5] if len(sys.argv) > 5 else 'all').split(',')
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 700
    for k in KS:
        for t in T:
            out = f'{OUT}/{t}_{"f" if FULL else ""}{k}_{TAG}.pkl'
            if os.path.exists(out):
                continue
            t0 = time.time()
            tr, te, feats, num, cat = load(t)
            A, R, H = halves(t, k)
            L = tr[tr.label != 'real'].reset_index(drop=True)
            fr = {}
            for m in M:
                if m == 'pool':
                    fr.update({'test': te, 'H': H, 'L': L})
                elif m == 'A':
                    fr['A'] = A
                else:
                    D = rows(m, t, k, cat)
                    if D is None:
                        print('missing', m, t, k, flush=True)
                        continue
                    fr[m] = D.iloc[: int(os.environ.get('NOLD', 400)) if m.startswith('o_') else n]
            fr = {a: v[feats].reset_index(drop=True) for a, v in fr.items() if len(v)}
            ctx = SEM and 'pool' not in M
            fr = {'test': te[feats].reset_index(drop=True), **fr} if ctx else fr
            Q = pd.concat(list(fr.values()), ignore_index=True)
            sm = None
            if SEM:
                from semi import sem_mask

                sm = np.zeros(len(Q), bool)
                sm[: len(te)] = sem_mask(t, k)
                assert list(fr)[0] == 'test'
            skip = np.arange(len(Q)) < len(te) if ctx else None
            r, q = cde(R, Q, feats, num, cat, modes=modes, seed=1000 + k, sem=sm, skip=skip)
            o = {'R': r}
            s = 0
            for a, v in fr.items():
                o[a] = q.iloc[s : s + len(v)].reset_index(drop=True)
                s += len(v)
            if ctx:
                o = {a: v for a, v in o.items() if a not in ('R', 'test')}
            pd.to_pickle(o, out + '.tmp')
            os.replace(out + '.tmp', out)
            print(
                t,
                k,
                TAG,
                'R',
                len(R),
                'queries',
                len(Q),
                'columns',
                len(feats),
                f'{time.time()-t0:.0f}s',
                flush=True,
            )
