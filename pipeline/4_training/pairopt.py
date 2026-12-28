"""weights of the three models behind the pair of generators 1 and 4 (main networks : trees of the pair : plain-value network) per table: every weight vector gets the label-free score (.5*all + pres) inside the finished mixture; an offset between the two generators is fitted for every vector and for the present one, so that only the separation counts; posterior average over the grid, honest gain on unseen halves of the rows, and the labelled rows of the two generators
python out/pairopt.py COMPO DETRUN MAINRUN FOLDER_NOW OUT.pkl      env PENP (penalty on the squared distance from the present weights, 6), MINH (.5)"""

import sys, os, itertools

A = sys.argv[1:]
CO_, DR_, MN_, NOW, OUTF = A[:5]
sys.path.insert(0, '.')
sys.path.insert(0, 'out')
PENP, MINH = float(os.environ.get('PENP', 6)), float(os.environ.get('MINH', 0.5))
sys.argv = ['x', CO_, DR_, MN_, '']
src = open('out/nnsel.py').read().split('for t in TB:')[0]
exec(src.split('"""', 2)[2], globals())
from joblib import Parallel, delayed

_mix = mix
DL = (-1.2, -0.8, -0.4, 0, 0.4, 0.8, 1.2)
G = np.array(
    [
        (a, b, c)
        for a in (0, 0.1, 0.3, 0.5, 0.7)
        for b in (0, 0.2, 0.4, 0.6)
        for c in (0, 0.2, 0.4, 0.6, 0.8, 1.0)
        if 0.7 <= a + b + c <= 1.4
    ]
)


def job(t):
    if not os.path.exists(f'out/{NOW}/{t}.pkl'):
        return t, None
    b = base(CO, DR, [t])[t]
    if not (b['q'][0] and b['q'][3]):
        return t, None
    M = model(MN, t, b['ids'])
    z = zpair(t, b['ids'])
    if z is None:
        return t, None
    s = S0(t)
    V = nm(model(NOW, t, b['ids']))
    c0 = np.array(P2 if t in FEW else P1)
    B0 = nm(1.03 * ((1 - s) * M + s * V))
    m = np.logaddexp(B0[:, 0], B0[:, 3])
    nT = b['nT']
    Y = []
    lab = {}
    n = np.asarray(K[t]['n'], float)
    w = b['w']
    Q = None
    g = globals()
    CD = [(c, d) for c in np.vstack([c0, G]) for d in DL]
    for c, d in CD:
        p = c[0] * (M[:, 0] - M[:, 3]) + c[1] * np.nan_to_num(z) + c[2] * (V[:, 0] - V[:, 3]) + d
        B = B0.copy()
        B[:, 0] = m - np.logaddexp(0, -p)
        B[:, 3] = m - np.logaddexp(0, p)
        g['mix'] = lambda *a, **k: B
        x, y, _ = sc(t, M, V, z, b, s)
        Y.append(0.5 * x + y)
        if Q is None:
            Q = nm(B[:nT] + np.log(n + 1e-6))
        for gg in ('G1', 'G4'):
            q = np.where(b['lab'] == gg)[0]
            if len(q):
                h = int(gg[1]) - 1
                yy = n.copy()
                yy[h] = 0
                X = B + np.log(np.maximum(yy / yy.sum(), 1e-3))[None]
                v = B[:, h] - np.logaddexp.reduce(np.delete(X, h, 1), 1)
                lab.setdefault(gg, []).append(wauc(v[q + nT], v[:nT], w * (1 - np.exp(Q[:, h]))))
    g['mix'] = _mix
    Y = np.array(Y)
    D_ = np.array([d for _, d in CD])
    C_ = np.array([c for c, _ in CD])
    i0 = np.arange(len(DL))
    i1 = np.arange(len(DL), len(CD))
    pen = -PENP * ((C_ - c0) ** 2).sum(1) - D_**2 / 2 / 0.6**2
    soft = lambda q: np.exp(q - q.max()) / np.exp(q - q.max()).sum()

    def gain(a_, b_, k=1.0):
        p0, p1 = soft(k * Y[i0][:, a_].sum(1) + pen[i0]), soft(k * Y[i1][:, a_].sum(1) + pen[i1])
        return k * ((p1 @ Y[i1][:, b_]).sum() - (p0 @ Y[i0][:, b_]).sum())

    rs = np.random.RandomState(int(t[1:]))
    h = []
    for _ in range(40):
        u = rs.rand(Y.shape[1]) < 0.5
        h += [gain(u, ~u, 2.0) / 1.0, gain(~u, u, 2.0) / 1.0]
    al = np.ones(Y.shape[1], bool)
    p = soft(Y[i1].sum(1) + pen[i1])
    G_ = C_[i1]
    r0 = (soft(Y[i0].sum(1) + pen[i0]) @ Y[i0]).sum()
    yc = np.array(
        [
            np.logaddexp.reduce(
                Y[i1].sum(1)[j * len(DL) : (j + 1) * len(DL)]
                + pen[i1][j * len(DL) : (j + 1) * len(DL)]
                + PENP * ((G[j] - c0) ** 2).sum()
            )
            for j in range(len(G))
        ]
    ) - np.logaddexp.reduce(Y[i0].sum(1) + pen[i0])
    k0 = int(np.where(np.array(DL) == 0)[0][0])
    return t, dict(
        w=(p @ G_).round(3).tolist(),
        now=c0.tolist(),
        off=(round(float(soft(Y[i0].sum(1) + pen[i0]) @ D_[i0]), 2), round(float(p @ D_[i1]), 2)),
        honest=float(np.mean(h)),
        gain=gain(al, al),
        best=(G[int(yc.argmax())].tolist(), float(yc.max())),
        lab={k: (round(v[k0], 4), round(float(p @ np.array(v)[i1]), 4)) for k, v in lab.items()},
        Y=yc,
    )


if __name__ == '__main__':
    R = {t: r for t, r in Parallel(3)(delayed(job)(t) for t in ['T%02d' % i for i in range(1, 39)]) if r}
    tot = 0
    D = {}
    for t, r in R.items():
        k = r['honest'] > MINH
        tot += r['honest'] * k
        if k:
            D[t] = r['w']
        if k or r['lab'] or abs(r['honest']) > 0.4:
            print(
                t,
                'now',
                r['now'],
                '->',
                r['w'],
                'honest %+.1f gain %+.1f' % (r['honest'], r['gain']),
                'best',
                r['best'][0],
                '%+.1f' % r['best'][1],
                'offset now, new',
                r['off'],
                'KEEP' if k else '',
                'labelled now, new',
                r['lab'],
            )
    S = sum(r['Y'] for r in R.values())
    j = np.argsort(-S)[:4]
    print('one vector for all tables:', [(G[i].tolist(), round(float(S[i]), 1)) for i in j])
    print(
        'tables',
        len(R),
        'kept',
        len(D),
        'honest sum %.1f' % tot,
        'all %.1f' % sum(r['honest'] for r in R.values()),
    )
    pd.to_pickle(D, OUTF)
