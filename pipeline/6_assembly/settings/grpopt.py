"""Weights of model groups per table for the last step of the attribution: greedy steps of .1 from the finished mixture (group definitions and score as in out/grpw.py), a step needs a gain above MING nats and the total stays below MAXL; honest value = weights chosen on one half of the synthetic rows, scored on the other half (40 random halves).
python out/grpopt.py COMPO DETRUN RUN OUT.pkl [TABLES]      -> {table: {group: weight}} times SHR (.7) for the tables whose honest gain is above MINT"""

import sys, os

sys.path.insert(0, '.')
sys.path.insert(0, 'out')
A_ = sys.argv[1:]
os.environ['GRPW'] = os.environ.get('GRPW') or ' '.join(A_[:3])
sys.argv = ['x']
import grpw as W
from grpw import *

OUT = A_[3] if len(A_) > 3 else ''
T = A_[4].split(',') if len(A_) > 4 else ['T%02d' % i for i in range(1, 39)]
MING, MAXL, SHR, MINT = [
    float(os.environ.get(k, d)) for k, d in (('MING', 0.6), ('MAXL', 0.6), ('SHR', 0.7), ('MINT', 1.5))
]
GR = [g for g in os.environ.get('GRP', 'cn,ct,an,pn,on,r9,gt,q9,i9').split(',')]
PRE = os.environ.get('PRE14') == '1'


def groups(t):
    b = base(CO, DR, [t])[t]
    n = np.asarray(K[t]['n'], float)
    F = nm(model(RUN, t, b['ids']))
    R = {}
    if PRE:
        import tiltfin

        PC = tiltfin.corr(
            t,
            pd.MultiIndex.from_arrays(
                [np.r_[np.repeat('test', b['nT']), np.repeat('L', len(b['ids']) - b['nT'])], b['ids']]
            ),
            {'1', '4', '6'},
        )[0][:, 1:]
    for g in GR:
        X = []
        for m in W.G[g]:
            v = model(m if m.startswith('rawnn') else '@' + m, t, b['ids'])
            if v is None:
                continue
            if PRE and not m.startswith('rawnn'):
                v = v + PC
            v = nm(v)
            fam = 'rawnn' if m.startswith('rawnn') else m[:2]
            if fam not in NEW1 and n[0] > 5:
                v = swap(v, F, 0)
            if (
                t in ('T08', 'T27')
                and fam not in ('rawnn', 'q9', 'i9')
                and not (t == 'T27' and m.startswith('r9'))
            ):
                v = swap(v, F, 1)
            X.append(v)
        if X:
            R[g] = nm(np.mean(X, 0))
    return b, n, F, R


def fit(Z, F, w, q, lc, f):
    """Z group arrays, F finished; rows restricted already; f = factor for the penalty of the scale"""
    pen = -0.5 * (np.log(SC) / 0.25) ** 2 / f
    lam = {g: 0 for g in Z}
    L = F.copy()

    def val(L):
        S = [
            (w * np.logaddexp.reduce(X - np.logaddexp.reduce(X, 1)[:, None] + lc, 1)).sum()
            for X in (s * L for s in SC)
        ]
        v = np.array(S) + pen
        i = int(v.argmax())
        return v[i], i

    cur, i0 = val(L)
    while sum(lam.values()) < MAXL - 1e-9:
        best = None
        for g in Z:
            l2 = dict(lam)
            l2[g] += 0.1
            X = (1 - sum(l2.values())) * F + sum(l2[h] * Z[h] for h in Z if l2[h] > 0)
            v, i = val(X)
            if best is None or v > best[0]:
                best = (v, i, l2)
        if best is None or best[0] - cur < MING / f:
            break
        cur, i0, lam = best
    return lam, i0


def job(t):
    b, n, F, R = groups(t)
    nT = b['nT']
    w = b['w']
    k = w > 0.01
    q = n >= 5
    lc = np.log(q.sum() * n[q] / n[q].sum())
    if not R:
        return t, {}, 0, 0
    Z = {g: v[:nT][k][:, q] for g, v in R.items()}
    Fk = F[:nT][k][:, q]
    wk = w[k]
    N = len(wk)
    rs = np.random.RandomState(int(t[1:]) + 7)
    cv = []

    def sc(L, i, idx):
        X = SC[i] * L[idx]
        return (wk[idx] * np.logaddexp.reduce(X - np.logaddexp.reduce(X, 1)[:, None] + lc, 1)).sum()

    for _ in range(20):
        h = rs.rand(N) < 0.5
        for x, y in ((h, ~h), (~h, h)):
            lam, i = fit({g: v[x] for g, v in Z.items()}, Fk[x], wk[x], q, lc, 2.0)
            lam = {g: v * SHR for g, v in lam.items()}
            X = (1 - sum(lam.values())) * Fk + sum(lam[g] * Z[g] for g in Z)
            _, i0 = fit({}, Fk[x], wk[x], q, lc, 2.0)
            cv.append(2 * (sc(X, i, y) - sc(Fk, i0, y)))
    lam, i = fit(Z, Fk, wk, q, lc, 1.0)
    return t, {g: round(v * SHR, 3) for g, v in lam.items() if v > 0}, np.mean(cv), np.std(cv) / np.sqrt(20)


if __name__ == '__main__':
    R = Parallel(5)(delayed(job)(t) for t in T)
    D = {}
    tot = 0
    for t, l, c, s in R:
        keep = c > MINT and len(l) > 0
        tot += c if keep else 0
        D.update({t: l} if keep else {})
        print(t, 'honest gain %+.1f' % c, l, 'KEEP' if keep else '') if l or abs(c) > 0.5 else None
    pd.to_pickle(D, OUT)
    print('tables', len(D), 'sum of honest gains %.1f' % tot, 'all tables %.1f' % sum(r[2] for r in R))
