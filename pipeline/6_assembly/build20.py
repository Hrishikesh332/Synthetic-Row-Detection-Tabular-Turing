"""Submission builder: blend of finished runs -> calibration on cross-split copies -> hidden-donor evidence -> composition of the table -> scores.
python build20.py eval  "Z spec" "CV spec"             40 labelled pairs, step by step
python build20.py write OUT "Z spec" "CV spec"         -> ../submissions/OUT.csv
env: HW weight of the hidden-donor evidence (.5), ED / EA floors of the presence / share weights in detection / attribution (.3 / .03)"""

import sys
from hid2 import *
from compo2 import *
from common_i import *
from prod import halves
from joblib import Parallel, delayed

HW, ED, EA = (float(os.environ.get(k, v)) for k, v in (('HW', 0.5), ('ED', 0.3), ('EA', 0.03)))


def calibrated(t, zs, cvs):
    Z = mixz(zs, t)
    if cvs == 'none':
        return Z, Z.values
    LP, src = mixcv(cvs, t)
    s = np.where(np.isin(src, ['H', 'A']), 'H', src)
    y, w = calib_w(s)
    return Z, apply_cal(Z.values, fit_cal(LP, y, w))


def donor(t, Z, C, p, rounds=2):
    """row evidence for 'copied from a hidden real row' (G1, G2, G4), for every scored row"""
    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real']
    L = tr[tr.label != 'real']
    part = Z.index.get_level_values(0).values
    rid = Z.index.get_level_values(1).values
    q_ = np.where(part == 'test')[0]
    h_ = np.where(part == 'H')[0]
    l_ = np.where(part == 'L')[0]
    A = pd.concat([te.set_index('row_id')[F], R.set_index('row_id')[F], L.set_index('row_id')[F]])
    T = pd.concat(
        [
            te.set_index('row_id').loc[rid[q_], F],
            R.set_index('row_id').loc[rid[h_], F],
            L.set_index('row_id').loc[rid[l_], F],
        ]
    ).reset_index(drop=True)
    Rel = R[~R.row_id.isin(rid[h_])][F].reset_index(drop=True)
    ix = np.r_[q_, h_, l_]
    pr = np.maximum(p, 1e-6)
    B = np.zeros(len(Z))
    n = len(q_)
    for r in range(rounds):
        D = C[q_].copy()
        D[:, [1, 2, 4]] += HW * B[q_][:, None]
        q = np.exp(D - D.max(1, keepdims=True)) * pr
        q /= q.sum(1, keepdims=True)
        don = np.r_[q[:, [1, 2, 4]].sum(1), np.zeros(len(h_) + len(l_))]
        rw = np.r_[q[:, 0], np.ones(len(h_)), np.zeros(len(l_))]
        E = cells(T, Rel, F, num, cat, don, rw, 0.56 * len(R))
        b = total(E)
        B = np.zeros(len(Z))
        B[ix] = b
    return B


def final(L, p, pp, comp=True):
    w = np.maximum(pp, ED) if comp else np.ones(9)
    D = L - L[:, :1]
    syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * w).sum(1))
    return syn, att_score(L, p if comp else np.full(10, 0.1), EA)


def run(zs, cvs, T=TABLES, jobs=4, hid=True):
    C = dict(zip(T, Parallel(jobs)(delayed(calibrated)(t, zs, cvs) for t in T)))
    pin, o = eb([C[t][1][C[t][0].index.get_level_values(0) == 'test'] for t in T])
    cp = dict(zip(T, o))
    B = (
        dict(zip(T, Parallel(jobs)(delayed(donor)(t, *C[t], cp[t][0]) for t in T)))
        if hid
        else {t: np.zeros(len(C[t][0])) for t in T}
    )
    return C, cp, B


def ev40(T, S):
    """same measures as pure_ev.py. S[t] -> (index, synthetic, G1..G9)"""
    from scipy.stats import rankdata

    pw = PIPE()
    r = []
    for t in T:
        tr = load(t)[0]
        lab = tr.set_index('row_id').label
        if (tr.label != 'real').sum() == 0:
            continue
        ix, syn, G = S[t]
        part = ix.get_level_values(0).values
        rid = ix.get_level_values(1).values
        H, Q, L = part == 'H', part == 'test', part == 'L'
        w = pd.Series(pw[t]).reindex(rid[Q]).values
        l = lab.reindex(rid[L]).values
        for g in dict.fromkeys(l):
            x = np.where(L)[0][l == g]
            j = int(g[1]) - 1
            f = lambda a, b, wb=None: ra(
                np.r_[np.ones(len(a)), np.zeros(len(b))],
                np.r_[a, b],
                sample_weight=None if wb is None else np.r_[np.ones(len(a)), wb],
            )
            r.append((t, g, f(syn[x], syn[H]), f(syn[x], syn[Q], 1 - w), f(G[x, j], G[Q, j], w)))
    return pd.DataFrame(r, columns=['t', 'g', 'det', 'det_u', 'att']).set_index(['t', 'g'])


def PIPE():
    f = 'out/pipe_w.pkl'
    if not os.path.exists(f):
        S = pd.read_pickle('out/pipeA.pkl')
        pd.to_pickle(
            {
                t: dict(zip(d.row_id, 1 / (1 + np.exp(-(d.synthetic.rank(pct=True) - 0.75) / 0.05))))
                for t, d in S[S.part == 'test'].groupby('table')
            },
            f,
        )
    return pd.read_pickle(f)


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        zs, cvs = sys.argv[2:4]
        o = []
        Z0 = run(zs, 'none', hid=False)
        base = ev40(TABLES, {t: (Z0[0][t][0].index, *final(Z0[0][t][1], None, None, False)) for t in TABLES})
        C, cp, B = run(zs, cvs)
        pd.to_pickle((C, cp, B), 'out/build20.pkl')
        for nm, h, c in (
            ('calibrated', 0, False),
            ('+ composition', 0, True),
            ('+ hidden donors .3', 0.3, True),
            ('+ hidden donors .5', 0.5, True),
            ('+ hidden donors .8', 0.8, True),
            ('hidden donors .5, no composition', 0.5, False),
        ):
            S = {}
            for t in TABLES:
                L = C[t][1].copy()
                L[:, [1, 2, 4]] += h * B[t][:, None]
                S[t] = (C[t][0].index, *final(L, cp[t][0], cp[t][1], c))
            o.append((nm, ev40(TABLES, S)))
        print(
            f"{'blend as it is':34s} det {base.det.mean():.4f}  det_u {base.det_u.mean():.4f}  att {base.att.mean():.4f}"
        )
        for nm, D in o:
            d = D - base
            print(
                f'{nm:34s} det {D.det.mean():.4f} ({d.det.mean():+.4f} +- {d.det.std()/len(d)**.5:.4f})  det_u {D.det_u.mean():.4f} ({d.det_u.mean():+.4f})  att {D.att.mean():.4f} ({d.att.mean():+.4f} +- {d.att.std()/len(d)**.5:.4f})  mean {(D.det.mean()+D.att.mean())/2:.4f}'
            )
        d = o[3][1] - o[1][1]
        print('largest changes by the evidence')
        print(d[(d.abs().max(axis=1) > 0.004)].round(3).to_string())
    else:
        out, zs, cvs = sys.argv[2:5]
        C, cp, B = run(zs, cvs)
        ss = pd.read_csv(ROOT / 'sample_submission.csv')
        r = []
        for t in TABLES:
            Z, L = C[t][0], C[t][1].copy()
            L[:, [1, 2, 4]] += HW * B[t][:, None]
            syn, G = final(L, cp[t][0], cp[t][1])
            q = Z.index.get_level_values(0) == 'test'
            f = lambda x: 1 / (1 + np.exp(-x.clip(-40, 40)))
            d = pd.DataFrame(f(G[q]), columns=[f'G{i}' for i in range(1, 10)])
            d.insert(0, 'synthetic', f(syn[q]))
            d.insert(0, 'row_id', Z.index.get_level_values(1).values[q])
            d.insert(0, 'table', t)
            r.append(d)
        S = pd.concat(r)
        assert not S.row_id.duplicated().any()
        sub = ss[['row_id']].merge(S, on='row_id', how='left', validate='one_to_one')
        tab = sub.pop('table').values
        sub = sub[list(ss.columns)]
        sub.iloc[:, 1:] = sub.iloc[:, 1:].clip(0, 1).round(9)
        assert (
            len(sub) == len(ss)
            and np.isfinite(sub.iloc[:, 1:].values).all()
            and (sub.row_id == ss.row_id).all()
        )
        p = ROOT / f'submissions/{out}.csv'
        assert not os.path.exists(p), 'file exists'
        sub.to_csv(p, index=False)
        from scipy.stats import spearmanr

        for ref in ('sub_v17', 'sub_v19a'):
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
        print(p, len(sub), 'rows, present pairs', round(sum(x[1].sum() for x in cp.values())))
