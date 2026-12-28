"""Raw row as features for the neural network: numeric columns piecewise-linear over quantile bins of the released real rows, categorical columns one-hot (frequent levels). python rawf.py OUT KS WORKERS TABLES"""

import sys, os
from pool import *
import cde_prod
from prod import halves, FULL
from cde_x import NEWM, OLDM

PF = 'f' if FULL else ''
NB = int(os.environ.get('NBIN', 10))
NL = int(os.environ.get('NLEV', 16))
NNEW = int(os.environ.get('NNEW', 700))
NOLD = int(os.environ.get('NOLD', 400))


def one(t, k, out):
    f = f'{out}/{t}_{PF}{k}_a.pkl'
    if os.path.exists(f):
        return
    tr, te, feats, num, cat = load(t)
    A, R, H = halves(t, k)
    real = tr[tr.label == 'real']
    L = tr[tr.label != 'real'].reset_index(drop=True)
    fr = [('test', te), ('A', A)] + ([('H', H)] if len(H) else []) + ([('L', L)] if len(L) else [])
    for m in NEWM + OLDM + [x for x in os.environ.get('OLD', '').split(',') if x and x not in NEWM + OLDM]:
        D = cde_prod.rows(m, t, k, cat)
        if D is not None:
            fr.append((m, D.iloc[: NOLD if m not in NEWM else NNEW]))
    enc = []
    for c in feats:
        if c in num:
            v = real[c].dropna().values.astype(float)
            e = np.unique(np.quantile(v, np.linspace(0, 1, NB + 1)))
            if len(e) < 3:
                e = np.unique(v)
                e = np.r_[e, e[-1] + 1] if len(e) < 3 else e
            enc.append((c, 'n', e))
        else:
            enc.append((c, 'c', list(real[c].astype(str).value_counts().index[:NL])))

    def tf(D):
        o = {}
        for c, kind, e in enc:
            if kind == 'n':
                v = D[c].values.astype(float)
                for i in range(len(e) - 1):
                    x = (v - e[i]) / (e[i + 1] - e[i])
                    x = np.clip(x, None if i == 0 else 0, None if i == len(e) - 2 else 1)
                    o[f'rw_{c}_{i}'] = np.where(np.isfinite(x), np.clip(x, -3, 4), 0)
                if D[c].isna().any() or real[c].isna().any():
                    o[f'rw_{c}_na'] = np.isnan(v)
            else:
                s = D[c].astype(str).values
                hit = np.zeros(len(s), bool)
                for i, l in enumerate(e):
                    z = s == l
                    hit |= z
                    o[f'rw_{c}_L{i}'] = z
                o[f'rw_{c}_oth'] = ~hit
        return pd.DataFrame(o).astype(np.float16)

    r = {a: tf(D) for a, D in fr}
    cols = list(r['test'].columns)
    r = {a: v.reindex(columns=cols).fillna(0) for a, v in r.items()}
    pd.to_pickle(r, f)
    return t, k, len(cols)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    out, ks, W, T = (
        sys.argv[1],
        [int(x) for x in sys.argv[2].split(',')],
        int(sys.argv[3]),
        sys.argv[4].split(','),
    )
    os.makedirs(out, exist_ok=True)
    print([x for x in Parallel(W)(delayed(one)(t, k, out) for t in T for k in ks) if x])
