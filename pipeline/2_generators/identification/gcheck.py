"""Do the labelled rows look like the production copies of their generator?  Log densities under evaluators that were fitted on real rows only (reference of the same fit, disjoint from the fit rows), 10 or 30 bins per number column, numbers and categories apart, plus the marginal densities.
python gcheck.py run TABLES KS WORKERS      python gcheck.py show"""

import os

os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
import sys, glob, time
import numpy as np, pandas as pd, warnings

warnings.filterwarnings('ignore')
from joblib import Parallel, delayed

AL = {'G1': ['G1a', 'G1b'], 'G6': ['G6a', 'G6c']}
EV = [('rf5', 10, 0), ('rf5', 10, 1), ('lgb', 10, 0), ('lr', 10, 0), ('chow', 10, 0), ('rf5', 30, 0)]
NR = int(os.environ.get('NR', 150))
OUT = 'out/gcheck'


def rows(t, k, D='rows_tp'):
    import zstandard, pickle

    f = f'{D}/{t}_f{k}.pkl'
    return (
        pickle.loads(zstandard.ZstdDecompressor().decompress(open(f, 'rb').read()))
        if os.path.exists(f)
        else {}
    )


def job(t, k):
    f = f'{OUT}/{t}_{k}.pkl'
    if os.path.exists(f):
        return
    from ordfind import data
    from g1bn import chow

    t0 = time.time()
    tr, te, feats, num, cat, A, R, X, isn = data(t, k)
    L = tr[tr.label != 'real']
    P = rows(t, k)
    Z = rows(t, k, 'rows_tg')
    Fr = []
    for g in sorted(L.label.astype(str).unique()):
        Fr.append((f'{g}|L', L[L.label == g][feats]))
        for m in AL.get(g, [g]):
            if m in P:
                v = P[m]
                v = v[~v.blown.astype(bool)] if 'blown' in v and g != 'G6' else v
                Fr.append((f'{g}|{m}', v[feats].iloc[:NR]))
        if g == 'G1' and 'G1a' in Z:
            Fr.append(('G1|new', Z['G1a'][feats].iloc[:NR]))

    def enc(D):
        try:
            return X(D)
        except Exception:
            D = D.copy()
            return X(D)

    Q = np.vstack([enc(v) for _, v in Fr])
    S = np.concatenate([[a] * len(v) for a, v in Fr])
    XR = X(R)
    ok = np.isfinite(Q).all(1)
    Q, S = Q[ok], S[ok]
    d = len(feats)
    O = {}
    for kind, nb, oi in EV:
        Y = np.zeros(XR.shape, int)
        W = np.zeros(Q.shape, int)
        K = []
        for j in range(d):
            if isn[j]:
                e = np.unique(np.quantile(XR[:, j], np.linspace(0, 1, nb + 1)[1:-1]))
                Y[:, j] = np.searchsorted(e, XR[:, j], 'right')
                W[:, j] = np.searchsorted(e, Q[:, j], 'right')
                K.append(len(e) + 1)
            else:
                Y[:, j] = XR[:, j].astype(int)
                W[:, j] = Q[:, j].astype(int).clip(0)
                K.append(int(max(XR[:, j].max(), Q[:, j].max())) + 1)
        M = [(np.bincount(Y[:, j], minlength=K[j]) + 0.5) / (len(Y) + 0.5 * K[j]) for j in range(d)]
        n = len(W)
        if oi == 0 and kind == 'rf5':
            m_ = np.stack([np.log(M[j][W[:, j]]) for j in range(d)], 1)
            O[f'marg{nb} num'] = m_[:, isn].sum(1)
            O[f'marg{nb} cat'] = m_[:, ~isn].sum(1)
        G = np.zeros(Q.shape)
        if kind == 'chow':
            J = [(j, p) for j, p in chow(Y, K).items() if p]
        else:
            o = np.random.RandomState(77 + oi).permutation(d)
            J = [(j, list(o[:i])) for i, j in enumerate(o) if i]
        for j, p in J:
            if len(np.unique(Y[:, j])) < 2:
                continue
            if kind == 'chow':
                r = np.zeros(len(Y), int)
                q = np.zeros(n, int)
                Rr = 1
                for x in p:
                    r = r * K[x] + Y[:, x]
                    q = q * K[x] + W[:, x]
                    Rr *= K[x]
                T = np.zeros((Rr, K[j]))
                np.add.at(T, (r, Y[:, j]), 1)
                P_ = ((T + K[j] * M[j]) / (T.sum(1, keepdims=True) + K[j]))[q]
            else:
                f_ = lambda B_: np.hstack(
                    [B_[:, [x]].astype(float) if isn[x] else np.eye(K[x])[B_[:, x]] for x in p]
                )
                U, V = f_(Y), f_(W)
                if kind == 'lgb':
                    import lightgbm as lg

                    m = lg.LGBMClassifier(n_estimators=60, num_leaves=8, random_state=0, n_jobs=1, verbose=-1)
                elif kind == 'rf5':
                    from sklearn.ensemble import RandomForestClassifier as RF

                    m = RF(50, min_samples_leaf=5, random_state=0, n_jobs=1)
                else:
                    from sklearn.linear_model import LogisticRegression as LR

                    mu, sd = U.mean(0), U.std(0) + 1e-9
                    U, V = (U - mu) / sd, (V - mu) / sd
                    m = LR(max_iter=150)
                m.fit(U, Y[:, j])
                P_ = np.zeros((n, K[j]))
                P_[:, m.classes_] = m.predict_proba(V)
            P_ = 0.95 * P_ + 0.05 * M[j]
            G[:, j] = np.log(P_[np.arange(n), W[:, j]] / M[j][W[:, j]])
        for a, b in ((isn, 'num'), (~isn, 'cat')):
            O[f'{kind}{nb} {b}'] = O.get(f'{kind}{nb} {b}', 0) + G[:, a].sum(1)
    os.makedirs(OUT, exist_ok=True)
    pd.to_pickle((S, {a: np.asarray(v, np.float32) for a, v in O.items()}), f)
    return t, k, f'{time.time()-t0:.0f}s'


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        for r in Parallel(int(sys.argv[4]), return_as='generator_unordered', batch_size=1)(
            delayed(job)(t, int(k)) for k in sys.argv[3].split(',') for t in sys.argv[2].split(',')
        ):
            if r:
                print(r, flush=True)
    else:
        H = {}
        for f in sorted(glob.glob(f'{OUT}/T*_*.pkl')):
            t, k = os.path.basename(f)[:-4].split('_')
            H.setdefault(t, []).append(pd.read_pickle(f))
        R = []
        for t, Z in H.items():
            N = [n for n in Z[0][1] if np.std(Z[0][1][n]) > 1e-6]
            for a in sorted({x for S, _ in Z for x in S}):
                g, m = a.split('|')
                if m == 'L':
                    continue
                V = [np.column_stack([o[n] for n in N])[S == a] for S, o in Z if (S == a).any()]
                Lb = np.mean([np.column_stack([o[n] for n in N])[S == f'{g}|L'] for S, o in Z], 0)
                mu = np.array([v.mean(0) for v in V])
                Cw = np.mean([np.cov(v.T) for v in V], 0)
                nr = np.mean([len(v) for v in V])
                Cb = np.cov(mu.T) - Cw / nr if len(V) > 2 else 0 * Cw
                e, U = np.linalg.eigh(Cb)
                Cb = (U * e.clip(0)) @ U.T
                C = Cb + Cw / len(Lb) + Cb / len(V)
                s = np.sqrt(np.diag(C))
                C0 = C / np.outer(s, s)
                e, U = np.linalg.eigh(C0)
                kp = e > 0.03
                dl = (Lb.mean(0) - mu.mean(0)) / s
                q = U[:, kp].T @ dl
                R.append(
                    (
                        g,
                        t,
                        m,
                        len(V),
                        int(kp.sum()),
                        (q**2 / e[kp]).sum(),
                        ' '.join(f'{n}:{x:+.1f}' for n, x in zip(N, dl)),
                    )
                )
        D = pd.DataFrame(R, columns='gen table copy fits df chi2 z'.split()).sort_values(
            ['gen', 'copy', 'table']
        )
        pd.set_option('display.width', 400, 'display.max_colwidth', 260)
        print(D.round(1).to_string(index=False))
        print(D.groupby(['gen', 'copy'])[['df', 'chi2']].sum().round(1).to_string())
