"""plain-value trees put into the attribution posterior of an assembled run: raw9.py (which generator; tables with many number columns) and g14f.py (first against fourth generator).
python addraw.py NAME      changes out/build21_{NAME}.pkl      env WN, WR weights of networks and trees in the tables with at least NMIN number columns; W14 = net:raw weights of the pair G1-G4 in these tables, W14S in the others; RAWD, G14D folders (G14D: a+b = mean of two)
plain-value network rawnn.py (folder RAWN, where it exists): N3 = weights networks:trees:network of plain values in the tables with many number columns, N3S in the others; W14N, W14NS = networks : trees of the pair : plain-value network for the pair G1-G4"""

import os, sys
from common_i import *

E = lambda k, d: type(d)(os.environ.get(k, d))
WN, WR, NMIN = E('WN', 0.6), E('WR', 0.55), E('NMIN', 8)
P14 = [
    tuple(float(x) for x in os.environ.get(k, d).split(':'))
    for k, d in (('W14', '.4:.7'), ('W14S', '.8:.25'))
]
RD, GD = os.environ.get('RAWD', 'out/raw9'), os.environ.get('G14D', 'out/g14')
N3T = {
    t: tuple(float(v) for v in x.split('=')[1].split(':'))
    for x in os.environ.get('N3T', '').split(',')
    if x
    for t in x.split('=')[0].split('+')
}
ND = os.environ.get('RAWN', 'out/rawnn')
N3, N3S, W3, W3S = [
    tuple(float(x) for x in os.environ.get(k, d).split(':'))
    for k, d in (('N3', '.45:.25:.45'), ('N3S', '.8:0:.2'), ('W14N', '.3:.3:.5'), ('W14NS', '.6:.2:.3'))
]
nm = lambda B: B - np.logaddexp.reduce(B, 1)[:, None]


def al(R, t, ix):
    """rows of a result file in the order of the posterior"""
    n = R['nT'] if 'nT' in R else None
    te = load(t)[1]
    nT = len(te)
    r = pd.MultiIndex.from_arrays(
        [np.r_[np.repeat('test', nT), np.repeat('L', len(R['rid']) - nT)], R['rid']]
    )
    q = r.get_indexer(ix)
    return q


if __name__ == '__main__':
    f = f'out/build21_{sys.argv[1]}.pkl'
    A = dict(pd.read_pickle(f))
    o = []
    for t in list(A):
        num = load(t)[3]
        many = len(num) >= NMIN
        ix, L = A[t][0], np.asarray(A[t][1], float)
        gd = [d for d in GD.split('+') if os.path.exists(f'{d}/{t}.pkl')]
        h9 = os.path.exists(f'{RD}/{t}.pkl') and many
        hn = os.path.exists(f'{ND}/{t}.pkl')
        if not (gd or h9 or hn):
            continue
        b = L[:, 1:]
        s = np.logaddexp.reduce(b, 1)
        b = b - s[:, None]
        net = b[:, 0] - b[:, 3]
        B = b.copy()
        n4 = None
        if hn:
            R = pd.read_pickle(f'{ND}/{t}.pkl')
            q = al(R, t, ix)
            wn = q >= 0
            V = np.zeros_like(b)
            V[wn] = R['L'][q[wn]]
            n4 = V[:, 0] - V[:, 3]
        if h9:
            R = pd.read_pickle(f'{RD}/{t}.pkl')
            q = al(R, t, ix)
            w = q >= 0
        n3 = N3T.get(t, N3 if many else N3S)
        if h9 and hn:
            B[w] = n3[0] * b[w] + n3[1] * R['L'][q[w]] + n3[2] * V[w]
            B = nm(B)
        elif h9:
            B[w] = WN * b[w] + WR * R['L'][q[w]]
            B = nm(B)
        elif hn:
            a_ = n3
            B[wn] = (a_[0] + a_[1]) * b[wn] + a_[2] * V[wn]
            B = nm(B)
        if gd or hn:
            z = np.zeros(len(b))
            w = np.zeros(len(b), bool)
            for d in gd:
                R = pd.read_pickle(f'{d}/{t}.pkl')
                q = al(R, t, ix)
                w = q >= 0
                z[w] += R['z'][q[w]] / len(gd)
            p = B[:, 0] - B[:, 3]
            c = (W3 if many else W3S) if hn else P14[0 if many else 1]
            if gd and hn:
                p[w] = c[0] * net[w] + c[1] * z[w] + c[2] * n4[w]
            elif gd:
                p[w] = c[0] * net[w] + c[1] * z[w]
            m = np.logaddexp(B[:, 0], B[:, 3])
            B[:, 0], B[:, 3] = m - np.logaddexp(0, -p), m - np.logaddexp(0, p)
        N = np.column_stack([L[:, 0], B + s[:, None]])
        A[t] = (ix, N, *A[t][2:])
        o.append(f"{t}{'+raw' if h9 else ''}{'+g14' if gd else ''}{'+nn' if hn else ''}")
    os.path.islink(f) and os.unlink(f)
    pd.to_pickle(A, f)
    print('changed', len(o), ' '.join(o))
