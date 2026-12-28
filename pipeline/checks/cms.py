"""count-matched score of attribution models on the TEST rows without labels.  Only the generators that are there; for every model and table the class offsets b are first chosen so that the expected counts equal the known counts (then the shares are the maximum-likelihood shares of the model, class biases no longer matter), then the sum over the synthetic rows (weight P(synthetic)) of log( sum_g c_g e^b_g p_g / mean_g e^b_g p_g )
functions: load_models(..), score(L,w,n) ; python out/cms.py COMPO DETRUN NAME=SPEC ..   SPEC as in out/ucmp.py (run, folder, @tag, a+b:w)    env TABS, PT"""

import sys, os

sys.path.insert(0, '.')
from common_i import *

nm = lambda x: x - np.logaddexp.reduce(x, 1)[:, None]
_c = {}


def score(L, w, n, it=200, S0=0.7):
    """L rows x present generators (log posterior, equal prior), n known counts -> contribution per row, offsets; offsets with a normal prior of width S0"""
    c = n / n.sum()
    lc = np.log(c)
    P = np.exp(L - L.max(1, keepdims=True))
    W = w.sum()
    T = c * W
    b = np.zeros(len(n))
    K = len(n)
    for _ in range(it):
        e = c * np.exp(b)
        q = P * e
        s = q.sum(1)
        N = (w[:, None] * q / s[:, None]).sum(0)
        v = (w[:, None] * (q / s[:, None]) * (1 - q / s[:, None])).sum(0) + 1e-6
        g = T - N - b / S0**2
        b = b + np.clip(g / (v + 1 / S0**2), -0.5, 0.5)
        b -= b.mean()
        if np.abs(g).max() < 0.05:
            break
    e = np.exp(b)
    return w * np.log((P * (c * e)).sum(1) / ((P * e).sum(1) / K)), b


def getm(f, t, ids):
    if f[0] == '@':
        g = f'cv/{f[1:]}_{t}.pkl'
        if not os.path.exists(g) or os.path.getsize(g) < 1000:
            return None
        l = 0
        for k, v in pd.read_pickle(g).items():
            s = np.asarray(v[0]).astype(str)
            P = np.asarray(v[2], float)
            l = l + nm(np.log(np.vstack([P[s == 'test'], P[s == 'L']])[:, 1:10].clip(1e-6))) / 1.0
        l = l / len(pd.read_pickle(g))
        return nm(l) if len(l) == len(ids) else None
    if os.path.isdir('out/' + f):
        g = f'out/{f}/{t}.pkl'
        if not os.path.exists(g):
            return None
        z = pd.read_pickle(g)
        D = pd.DataFrame(nm(z['L'].astype(float)), index=np.asarray(z['rid']).astype(str))
    else:
        if f not in _c:
            _c[f] = pd.read_pickle(f'out/build21_a24{f}.pkl')
        ix, A = _c[f][t][:2]
        D = pd.DataFrame(nm(np.asarray(A, float)[:, 1:]), index=ix.get_level_values(1).values.astype(str))
    return D[~D.index.duplicated()].reindex(ids).values


def model(spec, t, ids):
    p = [x.split(':') for x in spec.split('+')]
    w = [float(x[1]) if len(x) > 1 else None for x in p]
    r = 1 - sum(x for x in w if x is not None)
    w = [r / w.count(None) if x is None else x for x in w]
    Z = [getm(x[0], t, ids) for x in p]
    return None if any(z is None for z in Z) else nm(sum(a * z for a, z in zip(w, Z)))


def base(CO, DR, T=None):
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')
    H = pd.read_pickle(f'out/build21_h24{DR}.pkl')
    o = {}
    for t in T or sorted(K):
        tr, te = load(t)[:2]
        lr = tr[tr.label != 'real']
        ids = np.r_[te.row_id.values, lr.row_id.values].astype(str)
        nT = len(te)
        k = K[t]
        ix, L = H[t][:2]
        L = pd.DataFrame(np.asarray(L, float), index=ix.get_level_values(1).values.astype(str))
        L = L[~L.index.duplicated()].reindex(ids).values[:nT]
        lev = k.get('lev', 0) or 0
        c = np.r_[(nT - k['S']) * np.exp(lev), k['n']]
        p = np.exp(L - L.max(1, keepdims=True)) * c
        w = 1 - p[:, 0] / p.sum(1)
        n = np.asarray(k['n'], float)
        q = np.asarray(k['pres'], float) > 0.5
        o[t] = dict(
            ids=ids, nT=nT, w=w, n=np.where(q, np.maximum(n, 5), 0), q=q, lab=lr.label.astype(str).values
        )
    return o


if __name__ == '__main__':
    B = base(sys.argv[1], sys.argv[2], os.environ['TABS'].split(',') if os.environ.get('TABS') else None)
    SRC = [x.split('=', 1) for x in sys.argv[3:]]
    R = {n: {} for n, _ in SRC}
    for t, b in B.items():
        M = [model(s, t, b['ids']) for _, s in SRC]
        if any(m is None for m in M):
            continue
        for (n, _), m in zip(SRC, M):
            R[n][t] = score(m[: b['nT']][:, b['q']], b['w'], b['n'][b['q']])[0]
    r0 = R[SRC[0][0]]
    print(len(r0), 'tables')
    for n, _ in SRC:
        d = np.concatenate([R[n][t] - r0[t] for t in r0])
        print(
            f'{n:10s} count-matched score {sum(v.sum() for v in R[n].values()):7.1f}  against the first {d.sum():+7.1f} ± {(d**2).sum()**.5:.1f}'
        )
    if os.environ.get('PT'):
        print(
            pd.DataFrame({n: {t: (R[n][t] - r0[t]).sum() for t in r0} for n, _ in SRC}).T.round(1).to_string()
        )
