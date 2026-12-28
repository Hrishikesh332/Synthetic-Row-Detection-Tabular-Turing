"""Strict hold-out: attribution (and detection against held-out real rows) on the copies of split f519, whose fit rows no training split has seen (tags *c) or has seen as usual (tags *l).
python hoev.py TABLES "a=ad:TAG,b=cv:TAG,.." "blend=a*.5+b*.5;.."     (env EVS split, PER=1 per generator)"""

import sys
from evs import *
from scipy.special import logsumexp
import re

C3_ = pd.read_pickle('out/compo3_w2.pkl')
MIXW = {'G1a': 0.5, 'G1b': 0.5, 'G6a': 0.5, 'G6c': 0.5, 'G6b': 0.15}
EVS = os.environ.get('EVS', 'f519')
n_ = lambda a: a - logsumexp(a, axis=1, keepdims=True)


def fold(l, SRC, w=True):
    o = np.full((len(l), 10), -1e9)
    for g in range(1, 10):
        c = [i for i, a in enumerate(SRC) if a[:2] == f'G{g}']
        o[:, g] = logsumexp(l[:, c] + (np.log([MIXW.get(SRC[i], 1.0) for i in c]) if w else 0), axis=1)
    if 'real' in SRC:
        o[:, 0] = l[:, SRC.index('real')]
    return o


def rows(kind, tag, t):
    """dict (source, number) -> row, matrix n x 10 of log values (column 0 = real or -1e9)"""
    if kind in ('ad', 'head', 'ps'):
        A = pd.read_pickle(f'ad/{tag}_{t}.pkl')
        P = []
        S = []
        for part in (f'hop:{EVS}', f'H:{EVS}'):
            if part not in A['O']:
                continue
            o = A['O'][part]
            S.append(np.asarray(o[1]).astype(str))
            P.append(
                fold(o[4], A['SRC'], False)
                if kind == 'head'
                else fold(o[3].sum(2) * 0.5, A['SRC']) if kind == 'ps' else fold(o[2].mean(2), A['SRC'])
            )
        s, l = np.concatenate(S), np.vstack(P)
    else:
        d = pd.read_pickle(f'cv/{tag}_{t}.pkl')
        s, _, p = d[EVS]
        s = np.asarray(s).astype(str)
        p = np.log(np.clip(p, 1e-12, None))
        l = np.column_stack(
            [
                p[:, 0],
                *[
                    p[:, g] if g != 6 else logsumexp(p[:, [6, 10]] if p.shape[1] > 10 else p[:, [6]], axis=1)
                    for g in range(1, 10)
                ],
            ]
        )
    return pd.MultiIndex.from_arrays([s, pd.Series(s).groupby(s).cumcount().values]), l


T = sys.argv[1].split(',')
N = dict((a.split('=')[0], a.split('=')[1].split(':')) for a in sys.argv[2].split(','))
B = [b for b in (sys.argv[3].split(';') if len(sys.argv) > 3 else []) if b]
r = []
EVL = EVS.split(',')
for EVS in EVL:
    for t in T:
        Q = {a: rows(*v, t) for a, v in N.items()}
        ix = None
        for a, (i, l) in Q.items():
            ix = i if ix is None else ix[ix.isin(i)]
        M = {
            a: l[pd.Series(np.arange(len(i)), index=i).reindex(ix).values.astype(int)]
            for a, (i, l) in Q.items()
        }
        src = np.array([x[0] for x in ix])
        lab = np.array([0 if x[0] != 'G' else int(x[1]) for x in src])
        isH = src == 'H'
        for b in B:
            nm, e = b.split('=')
            M[nm] = sum(
                float(p.split('*')[1])
                * np.column_stack(
                    [
                        M[p.split('*')[0]][:, 0] - logsumexp(M[p.split('*')[0]][:, 1:], axis=1),
                        n_(M[p.split('*')[0]][:, 1:]),
                    ]
                )
                for p in e.split('+')
            )
        c_ = C3_[t]
        pp = np.where(np.asarray(c_['pres'], float) > 0.05, np.asarray(c_['pres'], float), 0.0)
        sa = np.asarray(c_['n'], float)
        sa = sa / sa.sum()
        wt = np.zeros(len(src))
        for x in np.unique(src[lab > 0]):
            e = src == x
            wt[e] = 1 / len(np.unique([y for y in np.unique(src[lab > 0]) if y[:2] == x[:2]])) / e.sum()
        for nm, L in M.items():
            s9 = n_(L[:, 1:])
            real = L[:, 0] if nm in [b.split('=')[0] for b in B] else L[:, 0] - logsumexp(L[:, 1:], axis=1)
            dt = logsumexp(s9 + np.log(np.maximum(pp, 0.02)), axis=1) - real
            for g in range(1, 10):
                a = lab == g
                if not a.any() or pp[g - 1] <= 0:
                    continue
                q = lab > 0
                s = s9[:, g - 1] - logsumexp(np.delete(s9 + np.log(np.maximum(sa, 1e-3)), g - 1, 1), axis=1)
                mw = np.where(q & ~a, wt * np.maximum(sa, 0.01)[lab - 1], 0)
                r.append(
                    (
                        t,
                        nm,
                        g,
                        pp[g - 1],
                        wau(s, np.where(a, wt, 0), mw),
                        (
                            wau(dt, np.where(a, wt, 0), isH * 1.0)
                            if isH.any() and L[:, 0].max() > -1e8
                            else np.nan
                        ),
                    )
                )
D = pd.DataFrame(r, columns=['t', 'm', 'g', 'w', 'att', 'det'])
od = list(N) + [b.split('=')[0] for b in B]
if os.environ.get('PER', '1') == '1':
    print(D.pivot_table(index=['t', 'm'], columns='g', values='att', sort=False).round(3).to_string())
a = D.groupby(['t', 'm'], sort=False).apply(
    lambda x: pd.Series(dict(att=(x.att * x.w).sum() / x.w.sum(), det=(x.det * x.w).sum() / x.w.sum()))
)
print(a.unstack('t').reindex(od).round(4).to_string())
print(a.groupby('m').mean().reindex(od).round(4).to_string())
