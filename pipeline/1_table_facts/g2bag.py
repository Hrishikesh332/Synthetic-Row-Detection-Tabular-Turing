"""Head-to-head of a few candidate splits of G2: the log likelihood ratio real/glued of TabICL averaged over several draws of the context (much less noise than g2cand.py), then the evidence of the test rows and paired bootstrap differences to the split in use.
python g2bag.py TABLES RUN "SEED,SEED,used,.." BAGS NC"""

import sys, os, time

ARGB = sys.argv[1:]
sys.argv = ['x']
import warnings

warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, cde
from common_i import load
from cde import est

S_ = lambda b: ''.join('x' if a else '.' for a in b)


def sp(seed, d):
    m = np.zeros(d, bool)
    m[np.random.default_rng(seed).choice(d, int(round(0.4 * d)), replace=False)] = True
    return m


V8, CO = pd.read_pickle('votes8.pkl'), pd.read_pickle('out/compo3_w3G3.pkl')
RUNP = pd.read_pickle(f'out/build21_{ARGB[1]}.pkl')
NB, NC = int(ARGB[3]), int(ARGB[4])
MS = np.array([8, 15, 25, 35, 50, 80, 130, 180, 250, 350])


def ev(z, w, n, rows=False):
    ms = MS[MS < 0.4 * n]
    e = np.stack([w * np.logaddexp(np.log1p(-m / n), np.log(m / n) + np.clip(z, -8, 8)) for m in ms], 1)
    s = e.sum(0)
    return (e[:, s.argmax()], int(ms[s.argmax()])) if rows else (s.max(), int(ms[s.argmax()]))


for t in ARGB[0].split(','):
    t0 = time.time()
    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real'].reset_index(drop=True)
    L = tr[tr.label != 'real']
    d = len(F)
    rs = np.random.RandomState(int(t[1:]) + 1000)
    o = rs.permutation(len(R))
    h = min(500, int(0.25 * len(R)))
    H = R.iloc[o[:h]].reset_index(drop=True)
    C = R.iloc[o[h:]].reset_index(drop=True)
    Q = pd.concat([te[F], H[F], L[F]], ignore_index=True)
    nu = [c for c in F if c in num]
    ca = [c for c in F if c in cat]
    for c in nu:
        Q[c] = pd.to_numeric(Q[c], errors='coerce')
    XC, XQ = cde.encode(C, Q, nu, ca)
    od = [(nu + ca).index(c) for c in F]
    XC, XQ = np.asarray(XC)[:, od], np.asarray(XQ)[:, od]
    nt = len(te)
    XH = XQ[nt : nt + h]
    ix, L_, p = RUNP[t][:3]
    q = ix.get_level_values(0) == 'test'
    oo = pd.Series(np.arange(q.sum()), index=ix.get_level_values(1)[q]).reindex(te.row_id).values
    D = (np.asarray(L_)[q] - np.asarray(L_)[q][:, :1])[oo]
    pp = np.maximum(np.asarray(p, float), 1e-6)
    W = np.exp(D.clip(-40, 40)) * pp
    W /= W.sum(1, keepdims=True)
    w = W[:, 0] + W[:, 2]
    w = np.minimum(w, float(os.environ.get('WMAX', '1')))
    fs = list(V8[t][1])
    K = {}
    for s in ARGB[2].split(','):
        m = (
            np.array([bool(V8[t][0][0][0][fs.index(c)]) for c in F])
            if s == 'used'
            else (np.array([c == 'x' for c in s]) if set(s) <= set('x.') else sp(int(s), d))
        )
        K.setdefault(S_(m), []).append(s)
    ga, gb = rs.randint(0, h, 400), rs.randint(0, h, 400)
    Z = {s: 0.0 for s in K}
    T_ = {}
    for b in range(NB):
        n = min(NC, len(C))
        i = rs.permutation(len(C))[:n]
        a, b_ = rs.randint(0, len(C), n), rs.randint(0, len(C), n)
        for s in K:
            m = np.array([c == 'x' for c in s])
            X = np.vstack([XC[i], np.where(m[None], XC[a], XC[b_])])
            y = np.r_[np.zeros(n, int), np.ones(n, int)]
            e = est('c', b)
            e.fit(X, y)
            A = np.vstack([XQ, np.where(m[None], XH[ga], XH[gb])])
            v = np.concatenate([e.predict_proba(A[u : u + 2500]) for u in range(0, len(A), 2500)])
            Z[s] = Z[s] + np.log((v[:, 1] + 1e-5) / (v[:, 0] + 1e-5)) / NB
            T_.setdefault(s, []).append(ev(np.log((v[:nt, 1] + 1e-5) / (v[:nt, 0] + 1e-5)), w, nt)[0])
    k = int(max(float(CO[t]['n'][1]), 30))
    E = {}
    print(
        f"{t} G2 rows {CO[t]['n'][1]:.0f} P(present) {CO[t]['pres'][1]:.2f} bags {NB} context 2x{n} {time.time()-t0:.0f}s",
        flush=True,
    )
    for s in K:
        z = Z[s]
        zt, zh, zl, zg = z[:nt], z[nt : nt + h], z[nt + h : nt + h + len(L)], z[nt + h + len(L) :]
        E[s], m1 = ev(zt, w, nt, True)
        x1 = np.mean(
            [
                ev(np.r_[zh[rs.randint(0, h, nt - k)], zg[rs.randint(0, 400, k)]], np.ones(nt), nt)[0]
                for _ in range(20)
            ]
        )
        print(
            f"  {s} {'/'.join(K[s]):16s} evidence {E[s].sum():7.2f} rows {m1:3d} expected {x1:7.2f} single bags {np.mean(T_[s]):.1f} sd {np.std(T_[s]):.1f}",
            flush=True,
        )
    b0 = max(E, key=lambda s: E[s].sum())
    rb = np.random.RandomState(0)
    I = rb.randint(0, nt, (400, nt))
    for s in E:
        if s != b0:
            dd = E[b0] - E[s]
            bs = dd[I].sum(1)
            print(
                f"  best {'/'.join(K[b0])} minus {'/'.join(K[s])}: {dd.sum():.1f} +- {bs.std():.1f}",
                flush=True,
            )
