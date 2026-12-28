"""Which generator made a row?  Trees on the plain values and on rank differences of dependent columns, trained on every simulated fit; first and fourth generator with extra rows (they cost nothing).
python raw9.py TABLES WORKERS THREADS      -> out/raw9/{t}.pkl  (row ids of the test and labelled rows, log probabilities of G1..G9 with equal class weights)
env FITS largest number of fits, XR extra rows of G1 and G4, NR rounds, LV leaves, ML rows per leaf, K pairs, RT rate, TG output folder, HO = share of the real rows kept out (check), SEED"""

import sys, time
from g14d import *
from gcheck import rows
import lightgbm as lgb, glob

E_ = lambda k, d: type(d)(os.environ.get(k, d))
FITS, XR, NR, LV, ML, K, RT, SEED = (
    E_('FITS', 50),
    E_('XR', 40000),
    E_('NR', 500),
    E_('LV', 31),
    E_('ML', 150),
    E_('K', 60),
    E_('RT', 0.06),
    E_('SEED', 0),
)
OUT = os.environ.get('TG', 'out/raw9')
MM = ['G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']


def load_fit(t, k, feats, isn, num, cat, D):
    P = rows(t, k)
    Z = rows(t, k, 'rows_tg')
    o = []
    if 'G1a' in Z:
        o.append((1, codes(Z['G1a'][feats], feats, isn, num, cat, D)))
    for m in MM:
        if m in P:
            o.append((int(m[1]), codes(P[m][feats], feats, isn, num, cat, D)))
    return o


def old2(t, k):
    """fits 425-499 were made with outdated copies of the second generator"""
    return k < 500


def build(t, W):
    from common_i import load

    tr, te, D, feats, num, cat, X_, isn, h = setup(t)
    nn, S = pairs(D, feats, isn, num, cat)
    fs = sorted(
        {int(f.split('_f')[1][:-4]) for f in glob.glob(f'rows_tp/{t}_f*.pkl') if '/._' not in f},
        key=lambda k: (not 1000 <= k < 1100, not 1600 <= k < 1800, k),
    )[:FITS]
    O = Parallel(W)(delayed(load_fit)(t, k, feats, isn, num, cat, D) for k in fs)
    X, y = [], []
    for k, o in zip(fs, O):
        for c, z in o:
            if c == 2 and old2(t, k):
                continue
            X.append(z)
            y.append(np.full(len(z), c))
    if XR:
        a, b = many(t, XR, D, num, cat, feats, h, isn, D, W, 50000 + 100000 * SEED, m=1000, leafs=(20, 30))
        X += [a, b]
        y += [np.full(len(a), 1), np.full(len(b), 4)]
    lr = tr[tr.label != 'real']
    T = codes(pd.concat([te[feats], lr[feats]]), feats, isn, num, cat, D)
    return (
        np.concatenate(X),
        np.concatenate(y),
        T,
        np.r_[te.row_id.values, lr.row_id.values],
        len(te),
        lr.label.astype(str).values,
        nn,
        S,
        len(fs),
    )


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    W, TH = int(sys.argv[2]), int(sys.argv[3])
    for t in sys.argv[1].split(','):
        if os.path.exists(f'{OUT}/{t}.pkl'):
            continue
        t0 = time.time()
        X, y, T, rid, nT, lab, nn, S, nf = build(t, W)
        X, T = ext(X, nn, S, K), ext(T, nn, S, K)
        w = (1 / np.bincount(y, minlength=10).clip(1))[y]
        w = w / w.mean()
        s = time.time() - t0
        P = dict(
            objective='multiclass',
            num_class=9,
            num_leaves=LV,
            learning_rate=RT,
            feature_fraction=0.35,
            bagging_fraction=0.5,
            bagging_freq=1,
            min_data_in_leaf=ML,
            lambda_l2=50.0,
            verbose=-1,
            num_threads=TH,
            max_bin=127,
            seed=SEED,
        )
        q = lgb.train(P, lgb.Dataset(X, label=y - 1, weight=w, params=dict(max_bin=127, num_threads=TH)), NR)
        L = q.predict(T, raw_score=True, num_threads=TH)
        L = L - np.logaddexp.reduce(L, 1)[:, None]
        pd.to_pickle(dict(rid=rid, nT=nT, lab=lab, L=L.astype(np.float32)), f'{OUT}/{t}.pkl')
        print(
            t,
            'fits',
            nf,
            'rows',
            len(y),
            'features',
            X.shape[1],
            f'load {s:.0f}s all {time.time()-t0:.0f}s',
            flush=True,
        )
