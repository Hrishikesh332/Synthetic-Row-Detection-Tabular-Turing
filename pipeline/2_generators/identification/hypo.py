"""Which simulated mechanism do the labelled rows of a generator come from? For one table and one fit subset F: fingerprints of every hypothesis' rows and of
the labelled rows against the real rows outside F, a multi-class model over hypotheses (cross-validated), and the mean log-probability the labelled rows get."""

import sys, os, warnings, time, zlib, pickle

warnings.filterwarnings('ignore')
sys.path[:0] = ['.']
from common_i import *
import lightgbm as lgb
from sklearn.model_selection import KFold
import tabturing.features as TF
from tabturing.copies.grids import table_grids, round_to_grid

SCR = './store/'


def fmask(t, s, n, kind='py', frac=0.63):
    if kind == 'R':
        return np.loadtxt(f'{SCR}masks/{t}_{s}.txt').astype(bool)
    return np.random.RandomState(zlib.crc32(f'{t}|{s}'.encode()) % 2**31).rand(n) < frac


def matrix(t, R, frames):
    """frames: list of (name, DataFrame) of rows to describe against the reference rows R."""
    tr, te, feats, num, cat = load(t)
    X = pd.concat(
        [f[feats].assign(label=k, row_id=[f'{k}_{i}' for i in range(len(f))]) for k, f in frames],
        ignore_index=True,
    )
    for c in cat:
        X[c] = X[c].astype(str)
    H = R.iloc[:3].assign(row_id=['h0', 'h1', 'h2'], label='real')
    R = R.assign(row_id=[f'r{i}' for i in range(len(R))], label='real')
    tr0 = tr.iloc[:0]
    te0 = te.iloc[:40]
    l0, p0 = TF.load, TF.real_parts
    TF.load = lambda _: (tr0, te0, feats, num, cat)
    TF.real_parts = lambda *a, **k: (None, R, H)
    try:
        info, meta, cell, cols = TF.build(t, extra=X)
    finally:
        TF.load, TF.real_parts = l0, p0
    return info, TF.copy_matrix(info, meta, cell, cols)


P = dict(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.35,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=1,
)


def score(t, g, R, sims, seed=0, extra_real=True):
    """sims: dict name -> rows. Returns per-hypothesis: labelled mean log2-odds against the uniform guess, and the same number for held-out rows of the hypothesis itself."""
    tr, te, feats, num, cat = load(t)
    L = tr[tr.label == g]
    info, X = matrix(t, R, [('LAB', L)] + list(sims.items()))
    names = list(sims)
    lab = info.label.values
    m = np.isin(lab, names)
    y = np.array([names.index(v) for v in lab[m]])
    Xm = X[m].reset_index(drop=True)
    XL = X[lab == 'LAB']
    w = 1 / np.bincount(y)[y]
    w /= w.mean()
    o = np.zeros((len(y), len(names)))
    pl = np.zeros((len(XL), len(names)))
    for a, b in KFold(4, shuffle=True, random_state=seed).split(Xm):
        k = lgb.LGBMClassifier(random_state=seed, **P).fit(Xm.iloc[a], y[a], sample_weight=w[a])
        o[b] = k.predict_proba(Xm.iloc[b])
        pl += k.predict_proba(XL) / 4
    lo = lambda p: np.log2(np.maximum(p, 1e-6) * len(names))
    own = [lo(o[y == i][:, i]).mean() for i in range(len(names))]
    return pd.DataFrame(
        dict(
            h=names,
            lab=lo(pl).mean(0),
            own=own,
            acc=[(o[y == i].argmax(1) == i).mean() for i in range(len(names))],
        )
    )
