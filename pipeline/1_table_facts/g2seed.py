"""Likelihood ratio G2/real for the splits that the seeds 50400-50430 allow (plus the best split of the earlier votes): test rows, held-out real rows, glued rows, labelled rows.   CDEV=mps python g2seed.py TABLES NCTX NG   -> out/g2seed/{t}.npz"""

import os, sys, time, re, warnings

warnings.filterwarnings('ignore')
A_ = sys.argv[1:]
sys.argv = ['x', '1', '4']
import numpy as np, pandas as pd, torch, g2all, cde
from common_i import load

cde.DEV = os.environ.get('CDEV', 'mps')
src_ = open('g2fam.py').read()
exec(re.search(r"^S=\{.*\}$", src_, re.M).group(0))
KNOWN = dict(S)


def cand(t, d):
    k = int(round(0.4 * d))
    C = {}
    for s in (
        [int(x) for x in os.environ['ONLY'].split(',')] if os.environ.get('ONLY') else range(50400, 50431)
    ):
        v = set(np.random.default_rng(s).choice(d, k, replace=False).tolist())
        C.setdefault(tuple(i in v for i in range(d)), []).append(s)
    if t in KNOWN and (not os.environ.get('ONLY') or os.environ.get('KN') == '1'):
        C.setdefault(tuple(c == 'x' for c in KNOWN[t]), []).append(0)
    return np.array(list(C)), ['/'.join(map(str, v)) for v in C.values()]


def data(t, nctx, seed, ng, nho=400):
    tr, te, feats, num, cat = load(t)
    R = tr[tr.label == 'real'].reset_index(drop=True)
    Lb = tr[tr.label != 'real']
    d = len(feats)
    rs = np.random.RandomState(seed)
    ho = rs.permutation(len(R))
    h = min(nho, int(0.25 * len(R)))
    C = R.iloc[ho[h:]].reset_index(drop=True).iloc[:nctx]
    Hh = R.iloc[ho[:h]].reset_index(drop=True)
    S, nm = cand(t, d)
    gs = np.repeat(np.arange(len(S)), ng)
    a, b = rs.randint(0, h, len(gs)), rs.randint(0, h, len(gs))
    G = pd.DataFrame({c: np.where(S[gs, j], Hh[c].values[a], Hh[c].values[b]) for j, c in enumerate(feats)})
    Q = pd.concat([te[feats], Hh[feats], G[feats], Lb[feats]], ignore_index=True)
    nu = [c for c in feats if c in num]
    ca = [c for c in feats if c in cat]
    for c in nu:
        Q[c] = pd.to_numeric(Q[c], errors='coerce')
    XR, XQ = cde.encode(C, Q, nu, ca)
    o = [(nu + ca).index(c) for c in feats]
    XR, XQ = XR[:, o], XQ[:, o]
    src = np.r_[np.zeros(len(te)), np.ones(h), np.full(len(G), 2), np.full(len(Lb), 3)].astype(int)
    return (
        XR,
        XQ,
        S,
        nm,
        src,
        gs,
        [bool(c in num and len(np.unique(XR[:, j])) > 10) for j, c in enumerate(feats)],
        feats,
        Lb.label.values.astype(str),
    )


if __name__ == '__main__':
    OD = os.environ.get('OD', 'out/g2seed')
    os.makedirs(OD, exist_ok=True)
    for t in A_[0].split(','):
        f = f'{OD}/{t}.npz'
        if os.path.exists(f):
            continue
        t0 = time.time()
        XR, XQ, S, nm, src, gs, isn, feats, lab = data(
            t, int(A_[1]), int(os.environ.get('SD', '100')), int(A_[2])
        )
        d = len(feats)
        od = sorted(range(d), key=lambda j: isn[j])
        pos = {j: i for i, j in enumerate(od)}
        memo = {}

        def term(j, V):
            if (j, V) not in memo:
                memo[(j, V)] = g2all.cond1(XR, XQ, j, list(V), isn[j], 0).astype(np.float16)
                if len(memo) % 25 == 0 and cde.DEV == 'mps':
                    torch.mps.empty_cache()
                if len(memo) in (3, 20, 100):
                    print(t, 'conditionals', len(memo), f'{time.time()-t0:.0f}s', flush=True)
            return memo[(j, V)]

        def phi(U):
            U = sorted(U, key=pos.get)
            return sum(term(j, tuple(sorted(U[:i]))).astype(np.float32) for i, j in enumerate(U))

        full = phi(range(d))
        L = np.zeros((len(XQ), len(S), 2), np.float32)
        for i, s in enumerate(S):
            L[:, i] = phi(np.where(s)[0]) + phi(np.where(~s)[0]) - full
        np.savez_compressed(
            f,
            S=S,
            nm=np.array(nm),
            ST=L[src == 0],
            SR=L[src == 1],
            SG=L[src == 2],
            SL=L[src == 3],
            lab=lab,
            gs=gs,
        )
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
