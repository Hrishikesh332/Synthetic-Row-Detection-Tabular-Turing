"""Local score of blends of class-probability models (cv/) with models that give the two scores directly (sv/).
python evs.py TABLES SPEC ..    SPEC = 'P:tag=w,tag=w;D:tag=w;A:tag=w'   P = cv models (weights inside the group), D / A = weight of a direct detection / attribution model relative to the P group with weight 1
cv tags may also be used under D: (their detection score) ; same weighting as loc.py: pairs by the probability that they occur, held-out real rows, composition of the reference run"""

import sys
from loc_core import *

REF = pd.read_pickle(f"out/build21_{os.environ.get('REFRUN','em_em')}.pkl")
CO = pd.read_pickle('out/compo3_w2.pkl')


def parse(s):
    return {p[0]: [(x.split('=')[0], float(x.split('=')[1])) for x in p[2:].split(',')] for p in s.split(';')}


def scores(t, s, k, pp, sa, cache):
    q = parse(s)
    P = ','.join(f'{a}={w}' for a, w in q['P'])
    O = {a: cache(f'cv/{a}_{t}.pkl') for a, _ in q['P']}
    src, Cx, _ = mix(O, P, k)
    D = Cx - Cx[:, :1]
    det = np.log((np.exp(D[:, 1:].clip(-40, 40)) * np.maximum(pp, EPS)).sum(1))
    att = att_score(Cx, np.r_[0, sa], EPS)
    wd = wa = 1.0
    d, a = det * 1.0, att * 1.0
    for g, w in q.get('D', []):
        if os.path.exists(f'sv/{g}_{t}.pkl'):
            z = cache(f'sv/{g}_{t}.pkl')[k]
            assert (np.asarray(z[0]).astype(str) == src).all()
            d = d + w * z[2]
        else:
            z = cache(f'cv/{g}_{t}.pkl')[k]
            assert (np.asarray(z[0]).astype(str) == src).all()
            C2 = mix({g: cache(f'cv/{g}_{t}.pkl')}, f'{g}=1', k)[1]
            E = C2 - C2[:, :1]
            d = d + w * np.log((np.exp(E[:, 1:].clip(-40, 40)) * np.maximum(pp, EPS)).sum(1))
        wd += w
    for g, w in q.get('A', []):
        z = cache(f'sv/{g}_{t}.pkl')[k]
        assert (np.asarray(z[0]).astype(str) == src).all()
        a = a + w * z[3]
        wa += w
    return src, d / wd, a / wa


def job(t, SP):
    R0 = REF[t][3]
    s = R0.mean(0)
    rows = R0.sum(0)[1:]
    pp = np.clip((rows - 10) / 20, 0, 1)
    sa = s[1:] / s[1:].sum()
    r = []
    mem = {}

    def cache(f):
        if f not in mem:
            mem[f] = pd.read_pickle(f)
        return mem[f]

    for i, sp in enumerate(SP):
        q = parse(sp)
        need = (
            [f'cv/{a}_{t}.pkl' for a, _ in q['P']]
            + [
                (f'sv/{a}_{t}.pkl' if os.path.exists(f'sv/{a}_{t}.pkl') else f'cv/{a}_{t}.pkl')
                for a, _ in q.get('D', [])
            ]
            + [f'sv/{a}_{t}.pkl' for a, _ in q.get('A', [])]
        )
        if not all(os.path.exists(f) for f in need):
            return []
        ks = sorted(set.intersection(*[set(cache(f)) for f in need]), key=str)
        for k in ks:
            src, d, a = scores(t, sp, k, pp, sa, cache)
            lab = np.array([0 if x == 'H' else int(x[1]) if x[0] == 'G' else -1 for x in src])
            if not (lab == 0).any():
                continue
            wt = np.zeros(len(src))
            for g in range(10):
                m = lab == g
                for x in np.unique(src[m]):
                    wt[src == x] = 1 / len(np.unique(src[m])) / (src == x).sum()
            mixw = np.zeros(len(src))
            for g in range(1, 10):
                mixw[lab == g] = wt[lab == g] * sa[g - 1]
            for g in range(1, 10):
                m = lab == g
                if pp[g - 1] <= 0 or not m.any():
                    continue
                r.append(
                    (
                        i,
                        t,
                        str(k),
                        g,
                        pp[g - 1],
                        wau(d, np.where(m, wt, 0), (lab == 0) * 1.0),
                        wau(a[:, g - 1], np.where(m, wt, 0), np.where((lab > 0) & ~m, mixw, 0)),
                    )
                )
    return r


if __name__ == '__main__':
    from joblib import Parallel, delayed

    T = TABLES if sys.argv[1] == 'all' else sys.argv[1].split(',')
    SP = sys.argv[2:]
    R = pd.DataFrame(
        [x for q in Parallel(min(4, len(T)))(delayed(job)(t, SP) for t in T) for x in q],
        columns=['m', 't', 'k', 'g', 'w', 'det', 'att'],
    )
    X = R.groupby(['m', 't', 'g'])[['w', 'det', 'att']].mean().reset_index()
    W = lambda x, c: (x[c] * x.w).sum() / x.w.sum()
    b = None
    print(X.t.nunique(), 'tables:', ','.join(sorted(X.t.unique()))[:120])
    for i, sp in enumerate(SP):
        x = X[X.m == i]
        d, a = W(x, 'det'), W(x, 'att')
        b = b or (d, a)
        print(
            f'{sp[:78]:78s} score {(d+a)/2:.4f} ({(d+a-b[0]-b[1])/2:+.4f}) det {d:.4f} ({d-b[0]:+.4f}) att {a:.4f} ({a-b[1]:+.4f})'
        )
    if os.environ.get('PT') == '1':
        y = (
            X.assign(s=lambda z: (z.det + z.att) / 2)
            .groupby(['t', 'm'])[['det', 'att']]
            .apply(
                lambda g: pd.Series(
                    dict(
                        det=np.average(g.det, weights=X.loc[g.index, 'w']),
                        att=np.average(g.att, weights=X.loc[g.index, 'w']),
                    )
                )
            )
            .unstack('m')
        )
        print(y.round(4).to_string())
    if os.environ.get('PG') == '1':
        print(X.groupby(['g', 'm'])[['det', 'att']].mean().unstack('m').round(4).to_string())
