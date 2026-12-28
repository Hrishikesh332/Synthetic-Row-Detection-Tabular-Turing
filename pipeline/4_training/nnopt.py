"""mixture of the plain-value networks with different training lengths per table: every mixture of up to three folders in quarters gets the label-free score inside the finished mixture (.5*all + pres, functions of out/nnsel.py); the final weights are the average of all mixtures with weights exp(score - penalty for leaving the start mixture)
honest gain: weights from one half of the rows, score on the other half (mean over the candidate mixtures, 40 random halves)
python out/nnopt.py COMPO DETRUN MAINRUN START FOLDER,FOLDER,.. OUT.pkl [TABLES] [WORKERS]      env PENL (3), TAU (1), MINH smallest honest gain of a table that is changed (.5); SHF = factors for the share of the plain-value networks (default 1 = present share), PENS (2) penalty on log(factor)^2; output {table: {folder: weight, .., '_share': new share}}"""

import sys, os, itertools

A = sys.argv[1:]
CO_, DR_, MN_, START, FL, OUTF = A[:6]
TT = A[6].split(',') if len(A) > 6 and A[6] != 'all' else ['T%02d' % i for i in range(1, 39)]
W = int(A[7]) if len(A) > 7 else 4
FL = FL.split(',')
PENL, TAU, MINH, PENS = [
    float(os.environ.get(k, d)) for k, d in (('PENL', 3), ('TAU', 1), ('MINH', 0.5), ('PENS', 2))
]
SHF = [float(x) for x in os.environ.get('SHF', '1').split(',')]
sys.argv = ['x', CO_, DR_, MN_, '']
src = open('out/nnsel.py').read().split('for t in TB:')[0]
exec(src.split('"""', 2)[2], globals())
from joblib import Parallel, delayed


def cands(m):
    o = {}
    for k in (1, 2, 3):
        for c in itertools.combinations(range(m), k):
            for q in itertools.product((1, 2, 3, 4), repeat=k):
                if sum(q) == 4:
                    w = np.zeros(m)
                    w[list(c)] = np.array(q) / 4
                    o[tuple(w)] = w
    return np.array(list(o.values()))


def job(t):
    F = [f for f in FL if f != START and os.path.exists(f'out/{f}/{t}.pkl')]
    if (not F and len(SHF) == 1) or not os.path.exists(f'out/{START}/{t}.pkl'):
        return t, None
    F = [START] + F
    b = base(CO, DR, [t])[t]
    M = model(MN, t, b['ids'])
    z = zpair(t, b['ids'])
    s = S0(t)
    V = [nm(model(f, t, b['ids'])) for f in F]
    C0 = cands(len(F))
    X = []
    C = np.concatenate([C0] * len(SHF))
    FA = np.repeat(SHF, len(C0))
    for w, fa in zip(C, FA):
        x, y, _ = sc(t, M, nm(sum(a * v for a, v in zip(w, V) if a)), z, b, min(s * fa, 0.95))
        X.append(0.5 * x + y)
    X = np.array(X)
    i0 = int(np.where((C[:, 0] == 1) & (FA == 1))[0][0])
    X = X - X[i0]
    pen = -PENL * (1 - C[:, 0]) ** 2 - PENS * np.log(FA) ** 2

    def post(v):
        q = (v + pen) / TAU
        q = np.exp(q - q.max())
        return q / q.sum()

    p = post(X.sum(1))
    rs = np.random.RandomState(int(t[1:]))
    h = []
    for _ in range(40):
        u = rs.rand(X.shape[1]) < 0.5
        for a_, b_ in ((u, ~u), (~u, u)):
            h.append(2 * (post(X[:, a_].sum(1)) @ X[:, b_]).sum())
    return t, dict(
        w=dict(zip(F, (p @ C).round(3).tolist())),
        snew=round(float(min(s * np.exp(p @ np.log(FA)), 0.95)), 3),
        honest=float(np.mean(h)),
        gain=float((p @ X).sum()),
        best=float(X.sum(1).max()),
        single={
            f: round(float(X[int(np.where((C[:, j] == 1) & (FA == 1))[0][0])].sum()), 1)
            for j, f in enumerate(F)
        },
        s=float(s),
    )


if __name__ == '__main__':
    R = {t: r for t, r in Parallel(W)(delayed(job)(t) for t in TT) if r}
    tot = 0
    D = {}
    sh = lambda f: f.replace('rawnn_', '')
    for t, r in R.items():
        keep = r['honest'] > MINH
        tot += r['honest'] if keep else 0
        if keep:
            D[t] = {**r['w'], '_share': r['snew']}
        if keep or abs(r['honest']) > 0.4:
            print(
                t,
                'share %.2f>%.2f' % (r['s'], r['snew']),
                'honest %+.1f' % r['honest'],
                'gain %+.1f' % r['gain'],
                'KEEP' if keep else '    ',
                {sh(f): w for f, w in r['w'].items() if w >= 0.03},
                'single',
                {sh(f): v for f, v in r['single'].items()},
                flush=True,
            )
    print(
        'tables looked at',
        len(R),
        'changed',
        len(D),
        'sum of honest gains %.1f' % tot,
        'all tables %.1f' % sum(r['honest'] for r in R.values()),
    )
    pd.to_pickle(D, OUTF)
