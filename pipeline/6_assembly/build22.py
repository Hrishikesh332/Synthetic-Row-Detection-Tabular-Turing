"""Submission builder, version 22.  One blend of the new networks per table -> calibration (temperature + biases on copies and held-out real rows of the evaluation splits) -> hidden-donor evidence -> shares of the generators by EM
-> synthetic = log sum_g P(g present) p_g/p_real ; G# = log p_g - log sum_{h != g} share_h p_h.
python build22.py post OUT SPEC                 -> out/build21_OUT.pkl (same layout as build21: index, L, shares, posterior, syn, G, B)
python build22.py write OUT SPEC                -> the same and ../submissions/OUT.csv        SPEC = TAG=w,TAG=w[;T17:TAG=w,..]
env: HW weight of the donor evidence (0 = off), SRC=cv|z|both  where the test rows' predictions come from, FL floor of the detection weights"""

import sys
from build21 import *
import loc_core as lc
from joblib import Parallel, delayed

HW_ = float(os.environ.get('HW', 0.5))
SRC_ = os.environ.get('SRC', 'cv')
FLO = float(os.environ.get('FL', 0.03))


def spec_of(sp, t):
    q = sp.split(';')
    d = dict(x.split(':') for x in q[1:])
    return d.get(t, q[0])


def emq(LR, it=600, p0=None):
    q = np.r_[0.77, np.full(9, 0.23 / 9)] if p0 is None else p0.copy()
    for _ in range(it):
        W = LR + np.log(q + 1e-12)
        W = np.exp(W - np.logaddexp.reduce(W, 1)[:, None])
        q = W.mean(0)
    return q, W


def one22(t, sp):
    s = spec_of(sp, t)
    tags = [a.split('=')[0] for a in s.split(',')]
    have = [a for a in s.split(',') if os.path.exists(f"cv/{a.split('=')[0]}_{t}.pkl")]
    assert have, (t, s)
    s = ','.join(have)
    tags = [a.split('=')[0] for a in have]
    O = {g: pd.read_pickle(f'cv/{g}_{t}.pkl') for g in tags}
    ks = sorted(set.intersection(*[set(O[g]) for g in tags]), key=str)
    M = {k: lc.mix(O, s, k) for k in ks}
    kh = [k for k in ks if (M[k][0] == 'H').any()]
    X = np.concatenate([M[j][1][np.array([x == 'H' or x[0] == 'G' for x in M[j][0]])] for j in kh])
    y = np.concatenate(
        [[0 if x == 'H' else int(x[1]) for x in M[j][0] if x == 'H' or x[0] == 'G'] for j in kh]
    ).astype(int)
    cw = 1 / np.bincount(y, minlength=10)[y]
    f = lc.calfit(X, y, cw / cw.sum())
    tr, te = load(t)[:2]
    lr = tr[tr.label != 'real'].row_id.values
    P = []
    ix = pd.MultiIndex.from_arrays([['test'] * len(te) + ['L'] * len(lr), np.r_[te.row_id.values, lr]])
    if SRC_ in ('cv', 'both'):
        P += [np.vstack([f(M[k][1][M[k][0] == 'test']), f(M[k][1][M[k][0] == 'L'])]) for k in ks]
    if SRC_ in ('z', 'both'):
        Z = mixz(s, t)
        Z = Z[~Z.index.duplicated()].reindex(ix)
        w = max(len(ks), 1) * float(os.environ.get('ZW', 2))
        P = [np.mean(P, 0) * len(ks) + f(Z.values) * w] if P else [f(Z.values)]
        n = (len(ks) + w) if SRC_ == 'both' else 1
        P = [P[0] / n]
    C = np.mean(P, 0)
    q = ix.get_level_values(0) == 'test'
    p, _ = emq(C[q])
    B = np.zeros(len(C))
    L = C.copy()
    if HW_ > 0:
        B = donor21(t, pd.DataFrame(C, index=ix), C, p, True)
        L[:, [1, 2, 4]] += HW_ * B[:, None]
    p, R = emq(L[q])
    pp = np.clip((R.sum(0)[1:] - 10) / 20, 0, 1)
    D = L - L[:, :1]
    syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * np.maximum(pp, FLO)).sum(1))
    return ix, L, p, R, syn, att_score(L, p, FLO), B


def write(O, out):
    ss = pd.read_csv(ROOT / 'sample_submission.csv')
    r = []
    f = lambda x: 1 / (1 + np.exp(-x.clip(-40, 40)))
    for t in TABLES:
        ix, L, p, R, syn, G, B = O[t]
        q = ix.get_level_values(0) == 'test'
        d = pd.DataFrame(f(G[q]), columns=[f'G{i}' for i in range(1, 10)])
        d.insert(0, 'synthetic', f(syn[q]))
        d.insert(0, 'row_id', ix.get_level_values(1).values[q])
        d.insert(0, 'table', t)
        r.append(d)
    S = pd.concat(r)
    assert not S.row_id.duplicated().any()
    sub = ss[['row_id']].merge(S, on='row_id', how='left', validate='one_to_one')
    tab = sub.pop('table').values
    sub = sub[list(ss.columns)]
    sub.iloc[:, 1:] = sub.iloc[:, 1:].clip(0, 1).round(9)
    assert (
        len(sub) == len(ss) and np.isfinite(sub.iloc[:, 1:].values).all() and (sub.row_id == ss.row_id).all()
    )
    g = (
        Path(os.environ['SUBDIR']) / f'{out}.csv'
        if os.environ.get('SUBDIR')
        else ROOT / f'submissions/{out}.csv'
    )
    assert not os.path.exists(g), 'file exists'
    sub.to_csv(g, index=False)
    from scipy.stats import spearmanr

    for ref in ('sub_v19a', 'sub_v20a'):
        if not (ROOT / f'submissions/{ref}.csv').exists():
            continue
        v = pd.read_csv(ROOT / f'submissions/{ref}.csv')
        assert (v.row_id == sub.row_id).all()
        print(
            ref,
            'median rank correlation per table',
            {
                c: round(
                    float(np.median([spearmanr(v[c][tab == t], sub[c][tab == t])[0] for t in TABLES])), 3
                )
                for c in sub.columns[1:]
            },
        )
    print(g, len(sub), 'rows')


if __name__ == '__main__':
    m, out, sp = sys.argv[1:4]
    O = dict(zip(TABLES, Parallel(int(os.environ.get('EW', 4)))(delayed(one22)(t, sp) for t in TABLES)))
    pd.to_pickle(O, f'out/build21_{out}.pkl')
    N = sum((O[t][3].sum(0) for t in TABLES), np.zeros(10))
    print(
        out,
        'rows per class',
        N.round(0).astype(int).tolist(),
        'synthetic share %.3f' % (1 - N[0] / N.sum()),
        'pairs with >= 20 rows',
        np.sum([O[t][3].sum(0)[1:] >= 20 for t in TABLES], 0).tolist(),
    )
    if m == 'write':
        write(O, out)
