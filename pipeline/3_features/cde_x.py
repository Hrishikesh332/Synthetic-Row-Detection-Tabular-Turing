"""Plausibility features on another machine: export the encoded rows of a split, run them (k_cde.py on Kaggle), import the result as {CDE}/{table}_[f]{k}_a.pkl.
SEM=1 python cde_x.py export DIR KS TABLES|all SOURCES|all NNEW NOLD WORKERS      python cde_x.py import DIR OUT"""

import sys, glob
from pool import *
import cde_prod
from prod import halves, FULL
from cde import encode

NEWM = ['G1a', 'G1b', 'G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
OLDM = [
    'o_G1_c1',
    'o_G1_c2',
    'o_G3_tvr',
    'o_G4_n20',
    'o_G4_n7',
    'o_G6_dd8k',
    'o_G6_lr3',
    'o_G6_bl',
    'o_G7_arf',
    'o_G7_t100',
    'o_G8_bw3',
    'o_G8_bw3s',
    'o_G8_bw5',
    'o_G8_bw5s',
]
PF = 'f' if FULL else ''


def held_(t, k):
    from semi import held

    return held(t, k)


def exp(t, k, d, S, nn, no):
    f = f'{d}/{t}_{PF}{k}.npz'
    if os.path.exists(f):
        return 0
    tr, te, feats, num, cat = load(t)
    A, R, H = halves(t, k)
    L = tr[tr.label != 'real'].reset_index(drop=True)
    fr = (
        [('test', te)]
        + ([('A', A)] if os.environ.get('WITHA') == '1' else [])
        + ([('H', H)] if len(H) else [])
        + ([('L', L)] if len(L) else [])
    )
    for m in S:
        D = cde_prod.rows(m, t, k, cat)
        if D is None:
            print('missing', m, t, k, flush=True)
            if os.environ.get('MISSOK') == '1':
                continue
            return -1
        fr.append((m, D.iloc[: no if m.startswith('o_') else nn]))
    Q = pd.concat([v[feats] for _, v in fr], ignore_index=True)
    src = np.concatenate([[a] * len(v) for a, v in fr])
    bl = np.concatenate(
        [v.blown.values.astype(bool) if 'blown' in v else np.full(len(v), a == 'o_G6_bl') for a, v in fr]
    )
    nu = [c for c in feats if c in num]
    ca = [c for c in feats if c in cat]
    XR, XQ = encode(R, Q, nu, ca)
    o = [(nu + ca).index(c) for c in feats]
    sm = np.zeros(len(Q), bool)
    if os.environ.get('SEM') == '1':
        from semi import sem_mask

        sm[: len(te)] = sem_mask(t, k)
    np.savez_compressed(
        f,
        XR=XR[:, o],
        XQ=XQ[:, o],
        isnum=np.array([c in num for c in feats]),
        cols=np.array(feats),
        src=src,
        sem=sm,
        blown=bl,
        k=k,
        **(dict(held=held_(t, k)) if float(os.environ.get('SEMH', 0)) > 0 else {}),
    )
    return os.path.getsize(f)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    if sys.argv[1] == 'export':
        d, ks, T, S = sys.argv[2], [int(x) for x in sys.argv[3].split(',')], sys.argv[4], sys.argv[5]
        T = TABLES if T == 'all' else T.split(',')
        S = NEWM + OLDM if S == 'all' else NEWM if S == 'new' else S.split(',')
        os.makedirs(d, exist_ok=True)
        r = Parallel(int(sys.argv[8]))(
            delayed(exp)(t, k, d, S, int(sys.argv[6]), int(sys.argv[7])) for k in ks for t in T
        )
        print(
            'files',
            sum(x >= 0 for x in r),
            'incomplete',
            sum(x < 0 for x in r),
            'MB %.0f' % (sum(x for x in r if x > 0) / 1e6),
        )
    else:
        d, o = sys.argv[2], sys.argv[3]
        os.makedirs(o, exist_ok=True)
        n = 0
        for f in glob.glob(f'{d}/**/F_T*.npz', recursive=True):
            z = np.load(f)
            b = os.path.basename(f)[2:-4]
            F = pd.DataFrame(z['F'].astype(np.float16), columns=[str(c) for c in z['names']])
            s = np.r_[['R'] * (len(F) - len(z['src'])), z['src']].astype(str)
            pd.to_pickle({a: F[s == a].reset_index(drop=True) for a in dict.fromkeys(s)}, f'{o}/{b}_a.pkl')
            n += 1
        print('imported', n)
