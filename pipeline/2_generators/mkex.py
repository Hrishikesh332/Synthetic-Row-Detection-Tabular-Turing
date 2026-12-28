"""Copies fitted on sets of the exact hidden size (EXACT=1 in prod.py), written under the names of the sources they replace.   python mkex.py "KS FULL;KS FULL" WORKERS SRC=MECH,SRC=MECH TABLES   (env N rows per file, OUTD)"""

import sys, os

os.environ['EXACT'] = '1'
import prod
from prod import *
from joblib import Parallel, delayed

OUTD = os.environ.get('OUTD', 'rows_ex')
RR = int(os.environ.get('RR', 0))


def one(src, m, t, k, full):
    f = f'{OUTD}/{src}_{t}_{"f" if full else ""}{k}.parquet'
    if os.path.exists(f):
        return 0
    prod.FULL = full
    h = prod.halves
    prod.halves = lambda a, b, c=None: h(a, b, full)
    prod.fitset.__defaults__ = (full,)
    t0 = time.time()
    nf = NFIT.get(src, 1)
    try:
        S = (
            make(m, t, k, (k % 3 if src == 'G3' and full else 0) + RR)
            if nf == 1
            else pd.concat(
                [make(m, t, k, r + RR, int(np.ceil(N / nf))) for r in range(nf)], ignore_index=True
            )
            .sample(frac=1, random_state=1)
            .reset_index(drop=True)
        )
    except Exception as e:
        print('FAIL', src, m, t, k, repr(e)[:300], flush=True)
        return -1
    finally:
        prod.halves = h
    S.to_parquet(f + '.tmp', index=False)
    os.replace(f + '.tmp', f)
    return time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUTD, exist_ok=True)
    P = [(int(k), p.split()[1] == '1') for p in sys.argv[1].split(';') for k in p.split()[0].split(',')]
    W = int(sys.argv[2])
    M = [x.split('=') for x in sys.argv[3].split(',')]
    T = TABLES if sys.argv[4] == 'all' else sys.argv[4].split(',')
    t0 = time.time()
    r = Parallel(W, batch_size=1)(delayed(one)(a, b, t, k, f) for a, b in M for k, f in P for t in T)
    print(
        'exact copies done %.0fs, cpu %.0fs, files %d, failed %d'
        % (time.time() - t0, sum(x for x in r if x > 0), sum(x > 0 for x in r), sum(x < 0 for x in r))
    )
