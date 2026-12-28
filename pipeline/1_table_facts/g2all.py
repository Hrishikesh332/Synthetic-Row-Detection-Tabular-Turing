"""Exact likelihood ratio G2/real for EVERY column split of a small table (TabICLv2 conditionals, chain rule): log p(xA)+log p(xB)-log p(x). Each conditional p(xj | subset of earlier columns) is shared by many splits.
python g2all.py TABLES [DEV] [NCTX] [ORDER seed]  -> g2all/{t}_{o}.npz: S (splits x columns), ST (test rows x splits x 2 windows), SR (held-out real rows), SG (glued rows), gs (split of every glued row)"""

import sys, os, time, itertools, warnings

warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from cde import encode, num_feats
import cde

if not os.environ.get('CHILD'):
    from common_i import *


def data(t, nctx, seed, ng=10, nho=600):
    tr, te, feats, num, cat = load(t)
    R = tr[tr.label == 'real'].reset_index(drop=True)
    d = len(feats)
    k = round(0.4 * d)
    rs = np.random.RandomState(seed)
    ho = rs.permutation(len(R))
    h = min(nho, int(0.25 * len(R)))
    C = R.iloc[ho[h:]].reset_index(drop=True).iloc[:nctx]
    Hh = R.iloc[ho[:h]].reset_index(drop=True)
    S = np.array([np.isin(np.arange(d), c) for c in itertools.combinations(range(d), k)])
    gs = np.repeat(np.arange(len(S)), ng)
    a, b = rs.randint(0, h, len(gs)), rs.randint(0, h, len(gs))
    G = pd.DataFrame({c: np.where(S[gs, j], Hh[c].values[a], Hh[c].values[b]) for j, c in enumerate(feats)})
    G = G.astype(Hh[feats].dtypes.to_dict()) if False else G
    Q = pd.concat([te[feats], Hh[feats], G[feats]], ignore_index=True)
    nu = [c for c in feats if c in num]
    ca = [c for c in feats if c in cat]
    for c in nu:
        Q[c] = pd.to_numeric(Q[c], errors='coerce')
    XR, XQ = encode(C, Q, nu, ca)
    o = [(nu + ca).index(c) for c in feats]
    XR, XQ = XR[:, o], XQ[:, o]
    src = np.r_[np.zeros(len(te)), np.ones(h), np.full(len(G), 2)].astype(int)
    return (
        XR,
        XQ,
        S,
        src,
        gs,
        [bool(c in num and len(np.unique(XR[:, j])) > 10) for j, c in enumerate(feats)],
        feats,
    )


def cond1(XR, XQ, j, use, isnum, seed, maxq=8000):
    y, yq = XR[:, j], XQ[:, j]
    m = len(XQ)
    out = np.zeros((m, 2), np.float32)
    s = np.subtract(*np.quantile(y, [0.84, 0.16])) / 2 if isnum else 1
    s = s if s > 0 else y.std() + 1e-9
    if not isnum:
        lev = np.unique(y)
        cy = np.searchsorted(lev, y)
        w = np.where(np.isin(yq, lev), np.searchsorted(lev, yq).clip(0, len(lev) - 1), -1)
    if not use:
        if isnum:
            v = np.sort(y)
            return np.column_stack(
                [
                    np.log(
                        (np.searchsorted(v, yq + h, 'right') - np.searchsorted(v, yq - h, 'left') + 0.5)
                        / (len(v) + 1)
                    )
                    for h in (0.02 * s, 0.2 * s)
                ]
            ).astype(np.float32)
        c = np.bincount(cy, minlength=len(lev)) / len(cy)
        return np.repeat(np.log(np.where(w >= 0, c[w.clip(0)], 0) + 1e-4)[:, None], 2, 1).astype(np.float32)
    if not isnum and len(lev) < 2:
        return out
    e = cde.est('r' if isnum else 'c', seed)
    e.fit(XR[:, use], y if isnum else cy)
    for a in range(0, m, maxq):
        q = slice(a, a + maxq)
        if isnum:
            out[q] = np.column_stack(
                num_feats(e.predict(XQ[q][:, use], output_type='raw_quantiles'), yq[q], s)[1:3]
            )
        else:
            p = np.zeros((len(XQ[q]), len(lev)))
            p[:, e.classes_.astype(int)] = e.predict_proba(XQ[q][:, use])
            out[q] = np.log(np.where(w[q] >= 0, p[np.arange(len(p)), w[q].clip(0)], 0) + 1e-4)[:, None]
    return out


def run(t, nctx=3000, order=0, D=None, out='g2all', B=1e9):
    f = f'{out}/{t}_{order}.npz'
    if os.path.exists(f):
        return
    t0 = time.time()
    XR, XQ, S, src, gs, isn, feats = D or data(t, nctx, 100 + order)
    d = len(feats)
    od = list(range(d)) if order == 0 else list(np.random.RandomState(order).permutation(d))
    od = sorted(od, key=lambda j: isn[j]) if order == 0 else od
    pos = {j: i for i, j in enumerate(od)}
    memo = {}

    def term(j, V):
        key = (j, V)
        if key not in memo:
            memo[key] = cond1(XR, XQ, j, list(V), isn[j], order).astype(np.float16)
        return memo[key]

    def phi(U):
        U = sorted(U, key=pos.get)
        return sum(term(j, tuple(sorted(U[:i]))).astype(np.float32) for i, j in enumerate(U))

    full = phi(range(d))
    L = np.zeros((len(XQ), len(S), 2), np.float16)
    t1 = time.time()
    for i, s in enumerate(S):
        L[:, i] = phi(np.where(s)[0]) + phi(np.where(~s)[0]) - full
        if time.time() - t0 > B:
            print(t, 'out of time', flush=True)
            return
        if i in (5, 20, 60) or i % 200 == 199:
            print(
                t,
                'split',
                i + 1,
                'of',
                len(S),
                'conditionals',
                len(memo),
                f'{time.time()-t0:.0f}s',
                flush=True,
            )
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(f, S=S, ST=L[src == 0], SR=L[src == 1], SG=L[src == 2], gs=gs, cols=np.array(feats))
    print(
        t,
        'done',
        len(XR),
        'context rows',
        len(XQ),
        'scored rows',
        len(memo),
        'conditionals',
        f'{time.time()-t0:.0f}s',
        flush=True,
    )


if __name__ == '__main__' and sys.argv[1] == 'export':
    d, nctx = sys.argv[2], int(sys.argv[4])
    os.makedirs(d, exist_ok=True)
    for t in sys.argv[3].split(','):
        XR, XQ, S, src, gs, isn, feats = data(
            t,
            nctx,
            100,
            ng=max(
                2,
                int(
                    2000
                    / len(list(itertools.combinations(range(len(load(t)[2])), round(0.4 * len(load(t)[2])))))
                ),
            ),
        )
        np.savez_compressed(
            f'{d}/{t}.npz', XR=XR, XQ=XQ, S=S, src=src, gs=gs, isn=np.array(isn), cols=np.array(feats)
        )
        print(t, XR.shape, XQ.shape, len(S))
elif __name__ == '__main__':
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    for t in sys.argv[1].split(','):
        run(t, int(sys.argv[3]) if len(sys.argv) > 3 else 3000, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
