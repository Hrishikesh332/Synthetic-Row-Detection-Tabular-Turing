"""Which generators are present in the hard tables?  Every model has a small error of its level per generator.  Step 1: on the tables whose counts are known the offsets that a model needs are estimated (mean and spread per generator).
Step 2: for every composition that follows the count rule the likelihood of the synthetic test rows is maximised over offsets with exactly this prior; softmax over the compositions = P(present).
python out/msc2.py COMPO DETRUN HARDTABLES NAME=SPECKNOWN[=SPECHARD] ..        (SPECHARD for models that exist only in the hard tables, calibrated with a relative)      env SG extra spread (default 0), ONLY=1 prints the calibration only"""

import sys, os, itertools

sys.path.insert(0, '.')
sys.path.insert(0, 'out')
a = sys.argv[1:]
sys.argv = ['x']
from cms import *
from joblib import Parallel, delayed

CO, DR, HT = a[0], a[1], a[2].split(',')
SRC = [x.split('=') for x in a[3:]]
K = pd.read_pickle(f'out/compo3_{CO}.pkl')
KN = [t for t in sorted(K) if t not in ('T06', 'T23', 'T36', 'T27')]
LOO = bool(os.environ.get('LOO'))


def comps(S):
    k = min(7, int(S // 30))
    cap = 1.6 * S / k
    E = S - 30 * k
    q = int(E // (cap - 30) + 1e-9)
    r = E - q * (cap - 30)
    C = []
    for A in itertools.combinations(range(9), k):
        for B in itertools.combinations(A, q):
            R = [i for i in A if i not in B]
            for j in R if r > 1.5 and R else [None]:
                c = np.zeros(9)
                c[list(A)] = 30.0
                c[list(B)] = cap
                if j is not None:
                    c[j] += r
                elif R:
                    c[R] += r / len(R)
                C.append(c)
    return np.array(C)


def fit(L, w, C, mu, pr, it=60):
    """for every row of C: max over offsets b of  sum_i w_i log( sum_g C_g exp(b_g) P_ig / sum_g C_g exp(b_g) ) - pr*(b-mu)^2/2 : a level error of the model moves the shares that it sees from C to C*exp(b)"""
    n = len(C)
    b = np.tile(mu, (n, 1)).astype(float)
    lc = np.log(np.maximum(C / C.sum(1, keepdims=True), 1e-12))
    P0 = np.exp(L - L.max(1, keepdims=True))
    m0 = L.max(1)
    W = w.sum()

    def val(b):
        E = np.exp(lc + b)
        s = E.sum(1)
        D = P0 @ E.T
        return E, s, D

    for _ in range(it):
        E, s, D = val(b)
        q = (P0.T @ (w[:, None] / D)).T * E
        pi = W * E / s[:, None]
        b = b + (q - pi - pr * (b - mu)) / (pi + pr)
    E, s, D = val(b)
    q = (P0.T @ (w[:, None] / D)).T * E
    ll = (w[:, None] * (np.log(D) + m0[:, None])).sum(0) - W * np.log(s) - 0.5 * (pr * (b - mu) ** 2).sum(1)
    return ll, b, q


SCS = np.exp(np.arange(-0.6, 0.61, 0.15))


def known(t, s):
    b = base(CO, DR, [t])[t]
    m = model(s, t, b['ids'])
    if m is None:
        return None
    w = b['w']
    k = w > 0.01
    L = nm(m[: b['nT']][k])
    n = np.asarray(K[t]['n'], float)
    n = np.where(n < 5, 0, n)
    best = None
    for sc in SCS:
        ll, bb, q = fit(nm(sc * L), w[k], n[None], np.zeros(9), np.full(9, 2.0))
        v = ll[0] - 0.5 * (np.log(sc) / 0.25) ** 2
        if best is None or v > best[0]:
            best = (v, sc, np.where(n > 0, bb[0], np.nan), n)
    return best


_kn = {}


def calib(s, out=None):
    if s not in _kn:
        _kn[s] = [(t, r) for t, r in zip(KN, Parallel(4)(delayed(known)(t, s) for t in KN)) if r]
    R = [r for t, r in _kn[s] if t != out]
    B = np.array([r[2] for r in R])
    N = np.array([r[3] for r in R])
    mu = []
    sd = []
    for g in range(9):
        x = B[:, g]
        k = ~np.isnan(x)
        v = 1 / np.maximum(N[k, g], 1) * 1.0
        w = 1 / (v + 0.08)
        m = (w * x[k]).sum() / w.sum()
        mu.append(m * w.sum() / (w.sum() + 1 / 0.09))
        sd.append(np.sqrt(max((w * (x[k] - m) ** 2).sum() / w.sum(), 0.02)))
    return np.array(mu), np.array(sd), np.median([r[1] for r in R]), len(R)


def hard(t, s, mu, sd, sc0):
    b = base(CO, DR, [t])[t]
    m = model(s, t, b['ids'])
    if m is None:
        return None
    w = b['w']
    k = w > 0.01
    L = nm(m[: b['nT']][k])
    C = comps(float(K[t]['S']))
    sg = np.sqrt(sd**2 + float(os.environ.get('SG', 0)) ** 2)
    best = None
    for sc in sc0 * np.exp(np.arange(-0.3, 0.91, 0.3)):
        ll, bb, q = fit(nm(sc * L), w[k], C, mu, 1 / sg**2)
        z = np.logaddexp.reduce(ll) - np.log(len(ll)) - 0.5 * (np.log(sc / sc0) / 0.25) ** 2
        if best is None or z > best[0]:
            best = (z, sc, ll, C)
    z, sc, ll, C = best
    p = np.exp(ll - ll.max())
    p /= p.sum()
    return z, sc, (p[:, None] * (C > 0)).sum(0), (p[:, None] * C).sum(0), C[int(np.argmax(ll))], ll


f = lambda v, k=2: ' '.join(('%.' + str(k) + 'f') % x for x in v)
TOT = {t: 0 for t in HT}


def job(x, t):
    s = x[1]
    h = x[2] if len(x) > 2 else s
    mu, sd, sc0, nk = CALS[(s, t if LOO else None)]
    return hard(t, h, mu, sd, sc0)


CALS = {}
for x in SRC:
    for t in HT if LOO else [None]:
        CALS[(x[1], t)] = calib(x[1], t)
    if not LOO:
        mu, sd, sc0, nk = CALS[(x[1], None)]
        print(
            f'{x[0]:8s} calibration on {nk} tables: scale {sc0:.2f} offsets {f(mu)} spread {f(sd)}',
            flush=True,
        )
J = [(x, t) for x in SRC for t in HT]
RR = Parallel(int(os.environ.get('NJ', 5)))(delayed(job)(x, t) for x, t in J)
NM = {t: 0 for t in HT}
for (x, t), r in zip(J, RR):
    if r:
        TOT[t] = TOT[t] + r[5]
        NM[t] += 1
for t in HT:
    for (x, u), r in zip(J, RR):
        if u == t and r:
            print(
                f'   {t} {x[0]:6s} scale {r[1]:.2f} P(present) {f(r[2])} | expected {f(r[3],0)} | best {f(r[4],0)}'
                + (f' | true {f(np.asarray(K[t]["n"],float),0)}' if LOO else ''),
                flush=True,
            )
for t in HT:
    C = comps(float(K[t]['S']))
    l = TOT[t] / NM[t]
    p = np.exp(l - l.max())
    p /= p.sum()
    print(
        f'mean of the models {t} P(present) {f((p[:,None]*(C>0)).sum(0))} | expected {f((p[:,None]*C).sum(0),0)}'
    )
    if os.environ.get('SAVE'):
        S_ = globals().setdefault('S_', {})
        S_[t] = dict(pres=(p[:, None] * (C > 0)).sum(0), n=(p[:, None] * C).sum(0), p=p, C=C)
        pd.to_pickle(S_, os.environ['SAVE'])
