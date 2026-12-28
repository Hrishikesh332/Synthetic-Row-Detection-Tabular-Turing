"""Ranking of the splits scored by g2seed.py: calibrated ratio, test rows weighted with P(real or G2), held-out real rows for comparison, own glued rows, labelled G2 rows.   python g2seedev.py TABLES RUN"""

import sys, os

A_ = sys.argv[1:]
sys.argv = ['x']
from build21 import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc

O = pd.read_pickle(f'out/build21_{A_[1]}.pkl')
ms = (8, 15, 25, 35, 50, 80)
for t in A_[0].split(','):
    try:
        z = np.load(f"{os.environ.get('OD','out/g2seed')}/{t}.npz", allow_pickle=True)
    except Exception:
        print(t, 'not there')
        continue
    S, nm, ST, SR, SG, SL, lab, gs = [z[k] for k in ('S', 'nm', 'ST', 'SR', 'SG', 'SL', 'lab', 'gs')]
    own = SG[np.arange(len(gs)), gs]
    tr, te, F, num, cat = load(t)
    n = len(te)
    T = TR = TL = OW = 0
    for w in (0, 1):
        X = np.r_[own[:, w], SR[:, :, w].ravel()].clip(-40, 40)
        y = np.r_[np.ones(len(own)), np.zeros(SR[:, :, w].size)]
        W = np.r_[np.full(len(own), 1 / len(own)), np.full(SR[:, :, w].size, 1 / SR[:, :, w].size)]
        m = LogisticRegression(C=100).fit(X[:, None], y, W * len(own))
        a, b = m.intercept_[0], m.coef_[0, 0]
        f = lambda V: (a + b * V[..., w].clip(-40, 40)) / 2
        T, TR, TL, OW = T + f(ST), TR + f(SR), TL + f(SL), OW + f(own)
    ix, L, p = O[t][:3]
    q = ix.get_level_values(0) == 'test'
    o = pd.Series(np.arange(q.sum()), index=ix.get_level_values(1)[q]).reindex(te.row_id).values
    D = (np.asarray(L)[q] - np.asarray(L)[q][:, :1])[o]
    pp = np.maximum(np.asarray(p, float), 1e-6)
    W = np.exp(D.clip(-40, 40)) * pp
    W /= W.sum(1, keepdims=True)
    pr = W[:, 0] + W[:, 2]

    def ev(X, w, nn):
        E = np.array(
            [
                (np.logaddexp(np.log1p(-m / nn), np.log(m / nn) + X.clip(-30, 8)) * w[:, None]).sum(0)
                for m in ms
            ]
        )
        return np.logaddexp.reduce(E, 0) - np.log(len(ms)), np.array(ms)[E.argmax(0)]

    g, mm = ev(T, pr, n)
    gr, _ = ev(TR, np.ones(len(TR)), len(TR))
    k = np.argsort(-g)
    au = [
        auc(np.r_[np.ones((gs == i).sum()), np.zeros(len(TR))], np.r_[OW[gs == i], TR[:, i]])
        for i in range(len(S))
    ]
    m2 = max(float(pd.read_pickle('out/compo3_w3F.pkl')[t]['n'][1]), 1)
    ex = [
        m2 * np.log1p(m2 / n * (np.exp(OW[gs == i].clip(-30, 8)) - 1)).mean()
        + (n - m2) * np.log1p(m2 / n * (np.exp(TR[:, i].clip(-30, 8)) - 1)).mean()
        for i in range(len(S))
    ]
    gl = TL[lab == 'G2'].sum(0) if (lab == 'G2').any() else None
    print(
        t,
        'G2 rows expected %.0f' % m2,
        '| split seeds: evidence (real rows alone, scaled) rows, AUC of glued rows, evidence expected if true',
    )
    for i in k[:6]:
        print(
            '   ',
            ''.join('x' if b else '.' for b in S[i]),
            nm[i],
            '%.1f (%.1f) %d rows  AUC %.2f  expected %.1f' % (g[i], gr[i] * n / len(TR), mm[i], au[i], ex[i]),
            '' if gl is None else 'labelled %.0f' % gl[i],
        )
