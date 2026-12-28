"""Should a group of models weigh more in the finished attribution of single tables?  finished + lam*(group - finished), label-free score over the PRESENT generators (usc.py), lam chosen on one half of the synthetic test rows and scored on the other half.
Models with outdated copies of generator 1 (a1-a6, g*t) keep the finished odds of generator 1 against the rest; the same for generator 2 in T08 and T27 unless the model was trained with the right split.
python out/grpw.py COMPO DETRUN RUN [TABLES]     -> table of gains, out/grpw.pkl"""

import sys, os

sys.path.insert(0, '.')
sys.path.insert(0, 'out')
a = os.environ['GRPW'].split() if os.environ.get('GRPW') else sys.argv[1:]
sys.argv = ['x']
from cms import *
from joblib import Parallel, delayed

CO, DR, RUN = a[:3]
T = a[3].split(',') if len(a) > 3 else ['T%02d' % i for i in range(1, 39)]
K = pd.read_pickle(f'out/compo3_{CO}.pkl')
G = {
    'cn': ['c9a0', 'c9b0', 'd9a0', 'd9b0'],
    'ct': ['e90', 'e9s0', 'x90', 'z90', 'g90'],
    'an': [f'a{i}{x}0' for i in range(1, 7) for x in 'ab'],
    'pn': ['rawnn_k1'],
    'on': ['o9a0', 'o9b0'],
    'r9': ['r9a0', 'r9b0', 'k9a0', 'k9b0'],
    'gt': [f'g{i}0' for i in range(1, 7)] + ['h10', 'h20'],
    'q9': ['q9a0', 'q9b0'],
    'i9': ['i90'],
    'n8': ['rawnn_n8k', 'rawnn_n8b'],
    'kc': ['rawnn_k1c'],
    'w9': ['w90', 'w9q2500', 'w9q3500'],
    'u9': ['u9a0', 'u9b0'],
    'y9': ['y90', 'y9q2500', 'y9q3500'],
    'z9': ['z90', 'x90', 'e90', 'e9s0'],
    'st': ['s9a0', 's9b0', 't9a0', 't9b0', 'a9a0', 'a9b0'],
    'xa': [x + 'a0' for x in ('c9', 'd9', 'o9', 'u9', 'r9', 'k9', 'm9', 's9', 't9', 'a9')],
    'xb': [x + 'b0' for x in ('c9', 'd9', 'o9', 'u9', 'r9', 'k9', 'm9', 's9', 't9', 'a9')],
    'nl': ['rawnn_n24'],
}
NEW1 = {'c9', 'd9', 'e9', 'x9', 'z9', 'g9', 'o9', 'r9', 'k9', 'q9', 'i9', 'rawnn'}
LAM = np.array([0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8])
SC = np.exp(np.arange(-0.6, 0.61, 0.15))


def swap(m, f, g):
    """odds of generator g against the rest as in the finished run f"""
    o = [i for i in range(9) if i != g]
    m = m - np.logaddexp.reduce(m[:, o], 1)[:, None]
    r = f[:, g] - np.logaddexp.reduce(f[:, o], 1)
    m[:, g] = r
    return m - np.logaddexp.reduce(m, 1)[:, None]


def one(t):
    b = base(CO, DR, [t])[t]
    n = np.asarray(K[t]['n'], float)
    w = b['w']
    k = w > 0.01
    q = n >= 5
    F = nm(model(RUN, t, b['ids'])[: b['nT']])
    R = {}
    lc = np.log(q.sum() * n[q] / n[q].sum())

    def val(L):
        L = L[k][:, q]
        return np.stack(
            [
                (lambda Z: w[k] * np.logaddexp.reduce(Z - np.logaddexp.reduce(Z, 1)[:, None] + lc, 1))(s * L)
                for s in SC
            ],
            1,
        )

    pen = -0.5 * (np.log(SC) / 0.25) ** 2
    for g, ms in G.items():
        X = []
        for m in ms:
            v = model(m if m.startswith('rawnn') else '@' + m, t, b['ids'])
            if v is None:
                continue
            v = nm(v[: b['nT']])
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
            M = nm(np.mean(X, 0))
            R[g] = np.stack([val((1 - l) * F + l * M) for l in LAM])
    if not R:
        return t, {}
    N = k.sum()
    rs = np.random.RandomState(int(t[1:]))
    o = {}
    full = lambda A, idx, f: (A[:, idx].sum(1) / f + pen).max(1) * f
    for g, A in R.items():
        fu = (A.sum(1) + pen).max(1)
        fu = fu - fu[0]
        cv = []
        for _ in range(40):
            h = rs.rand(N) < 0.5
            for x, y in ((h, ~h), (~h, h)):
                sx = A[:, x].sum(1) * 2 + pen
                i, j = np.unravel_index(int(sx.argmax()), sx.shape)
                i0 = int(sx[0].argmax())
                cv.append((A[i][y][:, j].sum() - A[0][y][:, i0].sum()) * 2)
        o[g] = (fu, np.mean(cv))
    return t, o


if __name__ == '__main__':
    O = dict(Parallel(5)(delayed(one)(t) for t in T))
    pd.to_pickle(O, 'out/grpw.pkl')
    print(
        'gain of the label-free score (present generators) at lam',
        LAM[1:].tolist(),
        '; in brackets: chosen on one half, scored on the other',
    )
    for g in G:
        S = sum(O[t][g][0] for t in O if g in O[t]) if any(g in O[t] for t in O) else np.zeros(len(LAM))
        print(f'all tables with {g}: {sum(g in O[t] for t in O)}  ' + ' '.join(f'{x:+.1f}' for x in S[1:]))
    for t in T:
        print(
            t,
            ' | '.join(
                f'{g} ' + ' '.join(f'{x:+.0f}' for x in O[t][g][0][1:]) + f' ({O[t][g][1]:+.1f})'
                for g in O[t]
                if O[t][g][0].max() > 1.0
            ),
        )
