"""calibration of the detection trees from rows no model has seen (out/hondet_{t}.pkl) and the number of synthetic test rows it implies, against the exact number where the grids give it"""

import sys

sys.argv = ['x']
sys.path.insert(0, '.')
from common_i import *
from scipy.optimize import minimize

NT = pd.read_pickle('out/ntab.pkl')


def cal(z, y, w):
    f = lambda v: (w * np.logaddexp(0, -(2 * y - 1) * (v[0] + v[1] * z))).sum()
    r = minimize(f, [0.0, 1.0], method='Nelder-Mead')
    return r.x, f(r.x), f([0, 1])


def sfree(l):
    p = 0.25
    for _ in range(500):
        q = p * np.exp(l) / (p * np.exp(l) + 1 - p)
        p = q.mean()
    I = (np.exp(l) - 1) / (p * np.exp(l) + 1 - p)
    return p * len(l), len(l) / np.sqrt((I**2).sum())


for t in ('T27', 'T30', 'T06', 'T36', 'T23', 'T25'):
    R, ye, fe, ke = pd.read_pickle(f'out/hondet_{t}.pkl')
    D = pd.read_pickle(f'out/dtr/{t}.pkl')
    nT = D['nT']
    m = (ke == 1) | (ke == 3)
    y = (ye[m] > 0) * 1
    w = np.zeros(m.sum())
    w[y == 0] = 1 / (y == 0).sum()
    G = np.unique(ye[m][y == 1])
    for g in G:
        w[ye[m] == g] = 1 / (ye[m] == g).sum() / len(G)
    w /= 2
    N, S, wn = NT[t]
    o = np.argsort(-wn)[:3]
    print(t, 'generators', G, 'known S', ' '.join(f'{S[i]:.0f}({wn[i]:.2f})' for i in o))
    for nm, r, j in (('with held test rows', 200, 0), ('held, small trees', 350, 2)):
        if nm not in R:
            continue
        z = R[nm][r][m]
        v, a, b = cal(z, y, w)
        l = D['D'][:nT, j]
        s0, _ = sfree(l)
        s1, se = sfree(v[0] + v[1] * l)
        print(
            f'   {nm:22s} intercept {v[0]:+.3f} slope {v[1]:.3f} log loss {b:.4f} -> {a:.4f} | synthetic rows as is {s0:.0f}, calibrated {s1:.0f} +- {se:.0f}'
        )
C = {}
for t in ('T27', 'T30', 'T06', 'T36', 'T23', 'T25'):
    R, ye, fe, ke = pd.read_pickle(f'out/hondet_{t}.pkl')
    m = (ke == 1) | (ke == 3)
    y = (ye[m] > 0) * 1
    w = np.zeros(m.sum())
    w[y == 0] = 1 / (y == 0).sum()
    G = np.unique(ye[m][y == 1])
    for g in G:
        w[ye[m] == g] = 1 / (ye[m] == g).sum() / len(G)
    z = np.mean(
        [R[nm][r][m] for nm, r in (('with held test rows', 200), ('held, small trees', 350)) if nm in R], 0
    )
    C[t] = tuple(cal(z, y, w / 2)[0])
    l = pd.read_pickle(f'out/dtr/{t}.pkl')
    l = C[t][0] + C[t][1] * l['D'][: l['nT']].mean(1)
    s, se = sfree(l)
    print(
        t, 'mean of the settings: intercept %.3f slope %.3f -> synthetic rows %.0f +- %.0f' % (*C[t], s, se)
    )
pd.to_pickle(C, 'out/dtcal.pkl')
