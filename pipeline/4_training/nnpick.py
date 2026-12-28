"""share of the longer trained plain-value network (24,000 steps) in the mixture of the plain-value networks, per table, with the label-free score inside the finished mixture (functions of out/nnsel.py): .5*all + pres, small penalty for moving away from the start value; honest gain = share chosen on one half of the rows, scored on the other half
python out/nnpick.py COMPO DETRUN MAINRUN OLD NEW OUT.pkl      env LAM0 start value (.25), PENL strength (4), settings as for out/nnsel.sh"""

import sys, os

A = sys.argv[1:]
CO_, DR_, MN_, OLD, NEW, OUTF = A[:6]
sys.argv = ['x', CO_, DR_, MN_, '']
src = open('out/nnsel.py').read().split('for t in TB:')[0]
exec(src.split('"""', 2)[2], globals())
G = [0, 0.25, 0.5, 0.75, 1.0]
L0, PL_ = float(os.environ.get('LAM0', 0.25)), float(os.environ.get('PENL', 4))
pen = np.array([PL_ * (g - L0) ** 2 for g in G])
R_ = {}
rs = np.random.RandomState(0)
H = []
for t in ['T%02d' % i for i in range(1, 39)]:
    if not os.path.exists(f'out/{NEW}/{t}.pkl') or not os.path.exists(f'out/{OLD}/{t}.pkl'):
        continue
    b = base(CO, DR, [t])[t]
    M = model(MN, t, b['ids'])
    z = zpair(t, b['ids'])
    s = S0(t)
    V0, V1 = model(OLD, t, b['ids']), model(NEW, t, b['ids'])
    X = []
    for g in G:
        x, y, _ = sc(t, M, nm((1 - g) * V0 + g * V1), z, b, s)
        X.append(0.5 * x + y)
    X = np.array(X)
    v = X.sum(1) - pen
    i = int(v.argmax())
    h = []
    for _ in range(40):
        q = rs.rand(X.shape[1]) < 0.5
        j = int((2 * X[:, q].sum(1) - pen).argmax())
        h.append(2 * (X[j, ~q] - X[0, ~q]).sum())
    R_[t] = G[i]
    H.append(np.mean(h))
    d = X[-1] - X[0]
    print(
        t,
        'share %.2f' % s,
        'gain by weight',
        dict(zip(G, (X.sum(1) - X[0].sum()).round(1).tolist())),
        'chosen',
        G[i],
        'honest %+.1f' % H[-1],
        '| new alone %+.1f ± %.1f' % (d.sum(), d.std() * len(d) ** 0.5),
        flush=True,
    )
print('tables', len(R_), 'honest gain together %+.1f' % sum(H))
pd.to_pickle(R_, OUTF)
