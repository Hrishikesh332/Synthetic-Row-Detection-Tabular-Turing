"""Networks trained and evaluated on splits from several feature folders, for example references of different size.
python rx.py TAG "q:f50,f51;h:f50,f51" "q:2,3|h:2,3;h1:2,3" GROUPS TABLES     SUFFIX:splits -> folders fx_SUFFIX, coc_SUFFIX, .. ("q-cde:f50" = without the group cde); evaluation sets separated by | -> cv/{TAG}0_{t}.pkl, cv/{TAG}1_{t}.pkl (several passes of the same rows within a set are averaged)
env HELDS=n,..: in the splits of these folders 40 % of the likely-real test rows were kept out of the reference (semi.held, SEMH); they are extra real examples. NF folds over the test rows: a network never scores a test row it was trained on.
env SIZE="q=1,h=.667" : log2 of the relative reference size as an extra input that every member sees (needs RAWN=1); PASS=suffix list: test/L rows of further passes are scored too -> z/{TAG}_{t}.pkl (mean over the splits of the last evaluation suffix)"""

import sys
from nx import *


def spec(s):
    return [(a.split(':')[0], k) for a in s.split(';') for k in a.split(':')[1].split(',')]


def part_(sf, G):
    p = sf.split('-')
    return p[0], [g for g in G if g not in p[1:]], len([g for g in p[1:] if g in G])


if __name__ == '__main__':
    tag, TR, EG, G, T = (
        sys.argv[1],
        spec(sys.argv[2]),
        [spec(x) for x in sys.argv[3].split('|')],
        sys.argv[4].split(','),
        sys.argv[5].split(','),
    )
    SZ = {
        a.split('=')[0]: float(np.log2(float(a.split('=')[1])))
        for a in os.environ.get('SIZE', '').split(',')
        if a
    }
    HS = [x for x in os.environ.get('HELDS', '').split(',') if x]
    NF = int(os.environ.get('NF', 4))
    assert not HS or ENS % NF == 0
    for t in T:
        EV = list(dict.fromkeys(sum(EG, [])))
        out = f'cv/{tag}{len(EG)-1}_{t}.pkl'
        if os.path.exists(out):
            continue
        t0 = time.time()
        M, S, B, ST, N0 = [], [], [], [], None
        EX, ES = [], []
        FO, FX_ = [], []
        Tf = np.random.RandomState(77 + int(t[1:])).permutation(len(load(t)[1])) % NF
        for part, L_ in (('tr', TR), ('ev', EV)):
            for sf, k in L_:
                f_, g_, ms = part_(sf, G)
                X, names, src, bl = xblk(t, key(k), g_, f_)
                assert N0 or not ms, 'a complete part has to come first'
                N0 = N0 or names
                X = align(X, names, N0)
                if SZ:
                    X = np.column_stack([X, np.full(len(X), SZ[sf], np.float32)])
                if part == 'tr':
                    q = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                        [any(a.startswith(d) for d in DROP) for a in src]
                    )
                    lm = int(os.environ.get('LIMA', 0))
                    q = q & ((pd.Series(src).groupby(src).cumcount().values < lm) | (src == 'A')) if lm else q
                    M.append(X[q])
                    S.append(src[q])
                    B.append(bl[q])
                    ST.append(ms)
                    FO.append(np.full(int(q.sum()), -1))
                if part == 'tr' and sf in HS:
                    from semi import held

                    h = held(t, int(key(k)[1:]))
                    i = np.where(src == 'test')[0]
                    assert len(i) == len(h) and h.any(), (t, sf, k, len(i), len(h))
                    M.append(X[i[h]])
                    S.append(np.full(int(h.sum()), 'A', dtype=src.dtype))
                    B.append(np.zeros(int(h.sum()), bool))
                    ST.append(ms)
                    FO.append(Tf[h])
                if part == 'ev':
                    q = ~np.char.startswith(src, 'o_') & (src != 'R') & (src != 'A')
                    EX.append(X[q].astype(np.float32))
                    ES.append((sf, key(k), src[q], bl[q]))
                    f_ = np.full(len(src), -1)
                    f_[src == 'test'] = Tf if (src == 'test').sum() == len(Tf) else -1
                    FX_.append(f_[q])
        y = np.empty(sum(map(len, M)), int)
        w = np.zeros(len(y))
        of = np.repeat(ST, [len(x) for x in M])
        S_, B_ = np.concatenate(S), np.concatenate(B)
        for u in set(ST):
            y[of == u], w[of == u] = weights(S_[of == u], B_[of == u])
        for u in set(ST):
            w[of == u] /= w[of == u].mean()
        rw = float(os.environ.get('REALW', 1))
        if rw != 1:
            w[y == 0] *= rw
            w /= w.mean()
        M = np.concatenate(M)
        t1 = time.time()
        P = train_predict(
            M, y, w, EX, len(CL), **(dict(fold=np.concatenate(FO), fx=FX_, nf=NF) if HS else {})
        )
        Q = {(sf, str(k)): (s_, b_, p) for (sf, k, s_, b_), p in zip(ES, P)}

        def comb(v):
            return (
                v[0][0],
                v[0][1],
                np.exp(
                    (lambda l: l - np.log(np.exp(l).sum(1, keepdims=True)))(
                        np.mean([np.log(p.clip(1e-9)) for _, _, p in v], 0)
                    )
                ).astype(np.float32),
            )

        for i, E_ in enumerate(EG):
            R = {}
            for sf, k in E_:
                R.setdefault(key(k), []).append(Q[(sf, str(key(k)))])
            pd.to_pickle({k: comb(v) for k, v in R.items()}, f'cv/{tag}{i}_{t}.pkl')
        print(t, tag, M.shape, 'load %.0fs train %.0fs' % (t1 - t0, time.time() - t1), flush=True)
