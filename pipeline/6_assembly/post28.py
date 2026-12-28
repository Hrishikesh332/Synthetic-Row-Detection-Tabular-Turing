"""post28 = post27 + the same for generator 2 in the tables whose column split was wrong before (env G2NEW).
post27 = post17 with corrected copies of G1: env G1NEW=a9+g9 names the models trained with them; the odds of G1 against everything else come from these models only, all models share the odds among the other classes.
post17 = post16 with "-" instead of the cv tags: no check run of the table, fixed slope SLO instead of the calibration; KEV = evaluation splits used.
Posterior of the networks trained with the cleaner reference, for the tables that have them; every other table and the G9 evidence (no G9 copies in splits f50-f61) are taken over from an earlier run.
python post15.py OUT BASERUN "T36,T23:CV=tag+tag;Z=tag,tagX ..."      specs separated by blanks: TABLES|cv tags (calibration, a=w,..)|z tags (a=w,..; @tag = test and labelled rows of cv/tag)[|direct detection models a=w]      env KW weight of the two evaluation splits' passes (1), COMPO=w2"""

import sys
from build22 import *

NEW9 = os.environ.get("NEW9", "1") == "1"
N9_ = (lambda x: x[0] == "G") if NEW9 else (lambda x: x[0] == "G" and x != "G9")
K_ = pd.read_pickle(f"out/compo3_{os.environ.get('COMPO','w2')}.pkl")
g6_ = CL.index('G6b')
KEEP_ = [i for i, c in enumerate(CL) if c != 'G6b']


def zmat(tag, t, ix):
    if tag[0] == '@':
        o = pd.read_pickle(f'cv/{tag[1:]}_{t}.pkl')
        l = 0
        for k, (s_, b_, p) in o.items():
            s_ = np.asarray(s_).astype(str)
            p = np.maximum(np.vstack([p[s_ == 'test'], p[s_ == 'L']]).astype(float), 1e-5)
            assert len(p) == len(ix), (tag, t, len(p), len(ix))
            v = np.log(p)
            l = l + v - np.logaddexp.reduce(v, 1)[:, None]
        return l / len(o)
    z = pd.read_pickle(f'z/{tag}_{t}.pkl')
    z = z[z.part != 'H']
    l = np.log(z[['zp_' + c for c in CL]].values.clip(1e-5))
    l = l - np.logaddexp.reduce(l, 1)[:, None]
    q = pd.DataFrame(l, index=pd.MultiIndex.from_arrays([z.part.values, z.row_id.values]))
    q = q[~q.index.duplicated()].reindex(ix)
    assert q.notna().all().all(), (tag, t)
    return q.values


NG = tuple(x for x in os.environ.get('G1NEW', '').split('+') if x)
N2 = {x.split('=')[0]: tuple(x.split('=')[1].split('+')) for x in os.environ.get('G2NEW', '').split(',') if x}
KEV = [x for x in os.environ.get('KEV', '').split(',') if x]
SLO = float(os.environ.get('SLO', 1.12))
HWD, HWA = float(os.environ.get('HWD', 0.75)), float(os.environ.get('HWA', 0.4))


def donor3(t, C, p, ix, rounds=3):
    """hidden-donor evidence with the exact size of the fit set; pairs of rows that share several rare values are kept (simd3.py: variant nosib); labelled G1, G2, G4 rows are certain copies of hidden rows"""
    from hid2 import cells_, exact_n

    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real'][F].reset_index(drop=True)
    L = tr[tr.label != 'real']
    part = ix.get_level_values(0).values
    rid = ix.get_level_values(1).values
    q_ = np.where(part == 'test')[0]
    l_ = np.where(part == 'L')[0]
    T = pd.concat(
        [te.set_index('row_id').loc[rid[q_], F], L.set_index('row_id').loc[rid[l_], F]]
    ).reset_index(drop=True)
    kl = np.isin(L.set_index('row_id').label.reindex(rid[l_]).values.astype(str), ['G1', 'G2', 'G4']).astype(
        float
    )
    pr = np.maximum(p, 1e-6)
    B = np.zeros(len(C))
    jx = np.r_[q_, l_]
    for r in range(rounds):
        D = C[q_].copy()
        D[:, [1, 2, 4]] += 0.7 * B[q_][:, None]
        q = np.exp(D - D.max(1, keepdims=True)) * pr
        q /= q.sum(1, keepdims=True)
        b = np.minimum(
            cells_(
                T,
                R,
                F,
                num,
                cat,
                np.r_[q[:, [1, 2, 4]].sum(1), kl],
                np.r_[q[:, 0], np.zeros(len(l_))],
                exact_n(t),
                sibs=0,
            ).sum(1),
            5.0,
        )
        B = np.zeros(len(C))
        B[jx] = b
    return B


G2X = {x.split('=')[0]: float(x.split('=')[1]) for x in os.environ.get('G2X', '').split(',') if x}


def glue(t, C, w):
    g = pd.read_pickle('out/g2post.pkl')[t]
    z = np.load(f"g2all2/{t}_{g['order']}.npz", allow_pickle=True)
    X = np.vstack([z['ST'], z['SL']])[:, :, g['w']].astype(float).clip(-40, 40)
    assert len(X) == len(C), (t, len(X), len(C))
    l = np.logaddexp.reduce(g['a'] + g['b'] * X + np.log(g['P'] + 1e-12), 1)
    C = C.copy()
    C[:, 2] += w * ((l - (C[:, 2] - C[:, 0])).clip(-12, 12))
    return C - np.logaddexp.reduce(C, 1)[:, None]


G2W = float(os.environ.get('G2W', 0))


def gscore(t, ix):
    """glue evidence of the test and labelled rows, mean over the contexts of the check splits; None where the table has none"""
    from scipy.special import logsumexp

    V = []
    part = ix.get_level_values(0).values
    for k in (2, 3):
        f = f"{os.environ.get('G2XD','out/g2x')}/{t}_{k}.pkl"
        if not os.path.exists(f):
            continue
        D, w = pd.read_pickle(f)
        v = np.concatenate(
            [
                logsumexp(np.where(np.isfinite(D[a]), D[a], 0), b=w[None], axis=1)
                for a in ('test', 'L')
                if a in D
            ]
        )
        assert len(v) == len(part), (t, k, len(v), len(part))
        V.append(v)
    return np.clip(np.mean(V, 0), -6, 6) if V else None


def fold6(Q):
    C = np.column_stack([np.logaddexp(Q[:, i], Q[:, g6_]) if CL[i] == 'G6' else Q[:, i] for i in KEEP_])
    return C - np.logaddexp.reduce(C, 1)[:, None]


def one14(t, cv, zs, base, dt=''):
    nocal = cv[0] == '-'
    tags = [] if nocal else [a.split('=')[0] for a in cv.split(',')]
    O = {g: pd.read_pickle(f'cv/{g}_{t}.pkl') for g in tags}
    ks = [] if nocal else sorted(set.intersection(*[set(O[g]) for g in tags]), key=str)
    ks = [k for k in ks if not (KEV and str(k) not in KEV)]
    M = {k: lc.mix(O, cv, k) for k in ks}
    n9 = (lambda A: A) if NEW9 else (lambda A: np.column_stack([A[:, :9], np.full(len(A), -40.0)]))
    if nocal:
        f = lambda A: A * SLO
    else:
        X = np.concatenate([M[j][1][np.array([x == 'H' or N9_(x) for x in M[j][0]])] for j in ks])
        y = np.concatenate(
            [[0 if x == 'H' else int(x[1]) for x in M[j][0] if x == 'H' or N9_(x)] for j in ks]
        ).astype(int)
        cw = 1 / np.bincount(y, minlength=10).clip(1)[y]
        f = lc.calfit(n9(X), y, cw / cw.sum())
    tr, te = load(t)[:2]
    lr = tr[tr.label != 'real'].row_id.values
    ix = pd.MultiIndex.from_arrays([['test'] * len(te) + ['L'] * len(lr), np.r_[te.row_id.values, lr]])
    P = 0
    n = 0
    kw = 0.0 if nocal else float(os.environ.get('KW', 1))
    if kw > 0:
        for k in ks:
            P = P + kw * f(n9(np.vstack([M[k][1][M[k][0] == 'test'], M[k][1][M[k][0] == 'L']])))
            n += kw
    SP = [(a.split('=')[0], float(a.split('=')[1])) for a in zs.split(',')]
    RS = {}
    r1 = [g for g, _ in SP if NG and g.lstrip('@').startswith(NG)]
    r2 = [g for g, _ in SP if t in N2 and g.lstrip('@').startswith(N2[t])]
    if r1:
        RS[1] = r1
    if r2:
        RS[2] = r2
    if RS:
        O_ = [i for i in range(10) if i not in RS]
        Po = 0
        od = {j: 0 for j in RS}
        wn = {j: 0.0 for j in RS}
        for g, w in SP:
            X_ = f(n9(fold6(zmat(g, t, ix))))
            r_ = np.logaddexp.reduce(X_[:, O_], 1)
            Po = Po + w * (X_[:, O_] - r_[:, None])
            n += w
            for j in RS:
                if g in RS[j]:
                    od[j] = od[j] + w * (X_[:, j] - r_)
                    wn[j] += w
        Po = Po / n
        Po = Po - np.logaddexp.reduce(Po, 1)[:, None]
        P = np.empty((len(Po), 10))
        P[:, O_] = Po
        for j in RS:
            P[:, j] = od[j] / wn[j]
        P = P * n
    else:
        for g, w in SP:
            P = P + w * f(n9(fold6(zmat(g, t, ix))))
            n += w
    C = P / n
    bx, bL = base[0], base[1]
    b = pd.DataFrame(bL, index=bx)
    b = b[~b.index.duplicated()].reindex(ix).values
    C[:, 9] = C[:, 9] if NEW9 else C[:, 0] + b[:, 9] - b[:, 0]
    C = C - np.logaddexp.reduce(C, 1)[:, None]
    if t in G2X:
        C = glue(t, C, G2X[t])
    q = ix.get_level_values(0) == 'test'
    k = K_[t]
    m = q.sum()
    p = np.maximum(np.r_[m - k['S'], k['n']] / m, 1e-5)
    p /= p.sum()
    L = C.copy()
    B = np.zeros(len(C))
    if HW_ > 0:
        B = donor3(t, C, p, ix)
        L[:, [1, 2, 4]] += HWA * B[:, None]
        Ld = C.copy()
        Ld[:, [1, 2, 4]] += HWD * B[:, None]
    else:
        Ld = L
    if G2W > 0:
        g_ = gscore(t, ix)
        Ld = Ld.copy()
        Ld[:, 2] += G2W * g_ if g_ is not None else 0.0
    D = Ld - Ld[:, :1]
    syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * np.maximum(k['pres'], FLO)).sum(1))
    for a in [x for x in dt.split(',') if x]:
        g, w = a.split('=')
        w = float(w)
        if not os.path.exists(f'sv/{g}_{t}.pkl'):
            print(t, 'no', g, flush=True)
            continue
        o = pd.read_pickle(f'sv/{g}_{t}.pkl')
        z = 0
        for kk, v in o.items():
            s_ = np.asarray(v[0]).astype(str)
            z = z + np.r_[v[2][s_ == 'test'], v[2][s_ == 'L']]
        z = z / len(o)
        assert len(z) == len(L)
        e = w / (1 + w) * (z - syn)
        e = e - np.median(e[q]) * 0
        L[:, 0] -= e
        C[:, 0] -= e
        syn = syn + e
    W = L[q] + np.log(p)
    R = np.exp(W - np.logaddexp.reduce(W, 1)[:, None])
    return ix, L, p, R, syn, att_score(L, p, FLO), B


if __name__ == '__main__':
    out, bs = sys.argv[1:3]
    BS = pd.read_pickle(f'out/build21_{bs}.pkl')
    J = []
    for s in sys.argv[3:]:
        T, cv, zs, *dt = s.split('|')
        J += [(t, cv, zs, dt[0] if dt else '') for t in T.split(',')]
    R = Parallel(3)(delayed(one14)(t, cv, zs, BS[t], dt) for t, cv, zs, dt in J)
    O = dict(BS)
    for (t, *_), r in zip(J, R):
        O[t] = r
    pd.to_pickle(O, f'out/build21_{out}.pkl')
    print(out, 'new tables', len(J))
