"""Submission builder, version 21: one blend per group of tables -> calibration on cross-split copies -> hidden-donor evidence -> EM shares of the generators in the table -> scores.
python build21.py eval          labelled pairs, compared with sub_v19a's model (b19) and with blend M
python build21.py write OUT     -> ../submissions/OUT.csv
Tables whose networks with related-table features (u8) are finished use them; NEWOTH=1: also the 20 other tables"""

import sys
from pathlib import Path
from build20 import *
from ev30 import em
from lbsim import wauc

FAM = 'T05,T11,T38,T15,T32,T35,T03,T16,T13,T10,T37,T02,T18,T21,T26,T19,T28,T20'.split(',')
M_ = 'r6=2,r4=1,r2g=2,xs2=1,tic=1,s7=1'
FL = float(os.environ.get('FL', 0.03))
HD = float(os.environ.get('HW', 0.5))
SF = os.environ.get('SF', 'u8=6,r2g=1,xs2=1,tic=.5,s7=.5')
SO = os.environ.get('SO', 'u8=3,r6=1,r2g=2,xs2=1,tic=1,s7=1')
HARD = ('T17', 'T36', 'T23', 'T06')
E8F = ('T03', 'T13', 'T16', 'T21', 'T26')
E8O = ('T31', 'T22', 'T24', 'T12', 'T33')


def specs(t):
    if (
        os.environ.get('NOE8') != '1'
        and os.path.exists(f'z/e8_{t}.pkl')
        and os.path.exists(f'cv/svR2_{t}.pkl')
    ):
        eb = os.path.exists(f'z/e8b_{t}.pkl')
        if t in E8F:
            return os.environ.get('SEF', 'e8=6,u8=2,r2g=1,xs2=1,tic=.5,s7=.5,xsb=2'), 'svR2=2,csb=1'
        if t in E8O:
            return os.environ.get('SEO', 'e8=4,u8=2,r2g=1,xs2=1,tic=1,s7=1'), (
                'svR2=2,cs=1' if t == 'T31' else 'svR2=2,ca=1,la=.5'
            )
        if t in HARD:
            return (
                ('e8b=5,e8=2,h4=1,h2=1,xs2=1,tic=1,s7=.5', 'sbR=2,sc1=1')
                if eb
                else (os.environ.get('SEH', 'e8=6,h4=1.5,h2=1.5,w2=.5,xs2=1,tic=1,s7=.5'), 'svR2=2,sc1=1')
            )
    return specs0(t)


def specs0(t):
    u = os.path.exists(f'z/u8_{t}.pkl')
    has = lambda tag: os.path.exists(f'z/{tag}_{t}.pkl')
    if t in FAM:
        return (SF + (',xsb=3' if has('xsb') else ''), 'sb1=2,csb=1') if u else (M_, 'ca=1,la=.6')
    if t == 'T17' and has('h4') and has('h2'):
        return ('h4=3,h2=3,w2=.5,tic=.5' + (',xsv=3' if has('xsv') else ''), 'sv1=1,sv2=1,csv=1')
    if t in HARD and has('h4') and has('h2'):
        return ('h4=3,h2=3,w2=1,r2g=1,xs2=1,tic=1,s7=.5' + (',u8=2' if u else ''), 'sc1=1,sc2=1,cs=.5')
    if t in HARD and has('w2') and os.environ.get('NOW2') != '1':
        return ('w2=4,r6=1,r2g=2,xs2=1,tic=1,s7=.5' + (',u8=2' if u else ''), 'sc1=2,sb0=1,cs=1')
    return (SO, 'ca=1,la=.6') if u and os.environ.get('NEWOTH', '1') == '1' else (M_, 'ca=1,la=.6')


def one(t, known, sp=None, cal=True, hd=True):
    zs, cvs = sp or specs(t)
    Z, C = calibrated(t, zs, cvs if cal else 'none')
    ix = Z.index
    q = ix.get_level_values(0) == 'test'
    p, _ = em(C[q])
    B = np.zeros(len(Z))
    if hd:
        B = donor21(t, Z, C, p, known)
    L = C.copy()
    L[:, [1, 2, 4]] += HD * B[:, None]
    p, R = em(L[q])
    s = p[1:] / p[1:].sum()
    w = np.maximum(s * 9, FL * 9)
    D = L - L[:, :1]
    syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * w).sum(1))
    return ix, L, p, R, syn, att_score(L, p, FL), B


def donor21(t, Z, C, p, known, rounds=2):
    """like build20.donor; known=True: labelled rows of G1, G2, G4 count as certain copies of hidden rows (their own scores are not used then)"""
    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real']
    L = tr[tr.label != 'real']
    part = Z.index.get_level_values(0).values
    rid = Z.index.get_level_values(1).values
    q_ = np.where(part == 'test')[0]
    h_ = np.where(part == 'H')[0]
    l_ = np.where(part == 'L')[0]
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
    kl = (
        np.isin(L.set_index('row_id').label.reindex(rid[l_]).values.astype(str), ['G1', 'G2', 'G4']).astype(
            float
        )
        if known
        else np.zeros(len(l_))
    )
    for r in range(rounds):
        D = C[q_].copy()
        D[:, [1, 2, 4]] += HD * B[q_][:, None]
        q = np.exp(D - D.max(1, keepdims=True)) * pr
        q /= q.sum(1, keepdims=True)
        don = np.r_[q[:, [1, 2, 4]].sum(1), np.zeros(len(h_)), kl]
        rw = np.r_[q[:, 0], np.ones(len(h_)), np.zeros(len(l_))]
        b = total(cells(T, Rel, F, num, cat, don, rw, 0.56 * len(R)))
        B = np.zeros(len(Z))
        B[ix] = b
    return B


def lab_ev(t, o, ref):
    """labelled rows against the test rows, weighted with the reference posterior `ref`"""
    ix, L, p, R, syn, G, B = o
    lab = load(t)[0].set_index('row_id').label
    part = ix.get_level_values(0).values
    l = lab.reindex(ix.get_level_values(1)[part == 'L']).values
    Q = part == 'test'
    r = []
    W = pd.DataFrame(ref[1], index=ref[0]).reindex(ix.get_level_values(1)[Q]).values
    for g in dict.fromkeys(l):
        x = np.where(part == 'L')[0][l == g]
        j = int(g[1])
        f = lambda s, wn: wauc(
            np.r_[s[x], s[Q]], np.r_[np.ones(len(x)), np.zeros(Q.sum())], np.r_[np.zeros(len(x)), wn]
        )
        r.append((t, g, W[:, j].sum(), f(syn, W[:, 0]), f(G[:, j - 1], 1 - W[:, 0] - W[:, j])))
    return r


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        T = [t for t in TABLES if (load(t)[0].label != 'real').any()]

        def job(t):
            o = {
                'v19a model': one(t, False, ('b19=1', 'none'), False, False),
                'M': one(t, False, (M_, 'ca=1,la=.6')),
                'new': one(t, False),
            }
            ref = [(v[0].get_level_values(1)[v[0].get_level_values(0) == 'test'], v[3]) for v in o.values()]
            W = ref[1]
            return [(k, *x) for k, v in o.items() for x in lab_ev(t, v, W)]

        D = pd.DataFrame(
            [x for q in Parallel(4)(delayed(job)(t) for t in T) for x in q],
            columns=['m', 't', 'g', 'n', 'det', 'att'],
        )
        D.to_pickle('out/build21_eval.pkl')
        D['fam'] = D.t.isin(FAM)
        for nm, k in (
            ('all pairs', D.n > -1),
            ('pairs present in the test', D.n > 8),
            ('present, related tables', (D.n > 8) & D.fam),
            ('present, other tables', (D.n > 8) & ~D.fam),
        ):
            x = D[k].groupby('m', sort=False)[['det', 'att']].mean()
            x['score'] = x.mean(axis=1)
            print(nm, int(k.sum() / 3))
            print(x.round(4).to_string())
        a = (
            D[D.m == 'new'].set_index(['t', 'g'])[['det', 'att']]
            - D[D.m == 'v19a model'].set_index(['t', 'g'])[['det', 'att']]
        )
        print(
            'against v19a model: better',
            int((a.sum(1) > 0).sum()),
            'worse',
            int((a.sum(1) < 0).sum()),
            'mean gain %.4f +- %.4f' % (a.mean(axis=1).mean(), a.mean(axis=1).std() / len(a) ** 0.5),
        )
    else:
        out = sys.argv[2]
        O = dict(zip(TABLES, Parallel(4)(delayed(one)(t, True) for t in TABLES)))
        pd.to_pickle(O, f'out/build21_{out}.pkl')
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
            len(sub) == len(ss)
            and np.isfinite(sub.iloc[:, 1:].values).all()
            and (sub.row_id == ss.row_id).all()
        )
        g = (
            Path(os.environ['SUBDIR']) / f'{out}.csv'
            if os.environ.get('SUBDIR')
            else ROOT / f'submissions/{out}.csv'
        )
        assert not os.path.exists(g), 'file exists'
        sub.to_csv(g, index=False)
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
        print(
            g,
            len(sub),
            'rows; tables with the new networks:',
            sum(specs(t)[0] != M_ for t in TABLES),
            '; estimated synthetic share %.3f' % np.mean([1 - O[t][3][:, 0].mean() for t in TABLES]),
        )
