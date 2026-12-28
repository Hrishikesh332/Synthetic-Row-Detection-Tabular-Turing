"""blends of single models on the labelled rows: attribution (and detection) AUC against the test rows weighted by the posterior of a finished run, and log loss among G2-G9
python out/labmix.py TABLES "name=tag*w+tag*w" ..      a tag = cv/{tag}0_{t}.pkl or cv/{tag}Ab0_{t}.pkl or a folder of plain-value results; a tag that a table does not have is left out of the blend"""

import sys

sys.path.insert(0, '.')
from common_i import *
from fit import CL
import functools


def wauc(s, wp, wn):
    o = np.argsort(s, kind='mergesort')
    s, wp, wn = s[o], wp[o], wn[o]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


RUN = os.environ.get('RUN', 'sub_v27d2')
K = pd.read_pickle(f'out/compo3_w3{RUN}.pkl')
A = pd.read_pickle(f'out/build21_a24{RUN}.pkl')
D_ = pd.read_pickle(f'out/build21_d24{RUN}.pkl')
g6 = CL.index('G6b')
KP = [i for i, c in enumerate(CL) if c != 'G6b']
nm = lambda Q: Q - np.logaddexp.reduce(Q, 1)[:, None]


@functools.lru_cache(None)
def post(tag, t):
    if os.path.isdir(tag):
        if not os.path.exists(f'{tag}/{t}.pkl'):
            return None
        L = pd.read_pickle(f'{tag}/{t}.pkl')['L'].astype(float)
        return np.column_stack([np.full(len(L), -50.0), L])
    f = next((x for x in (f'cv/{tag}0_{t}.pkl', f'cv/{tag}Ab0_{t}.pkl') if os.path.exists(x)), None)
    if f is None:
        return None
    l = 0
    for k, (s_, b_, p) in pd.read_pickle(f).items():
        s_ = np.asarray(s_).astype(str)
        p = np.vstack([p[s_ == 'test'], p[s_ == 'L']]).astype(float).clip(1e-6)
        v = np.log(p)
        l = l + v - np.logaddexp.reduce(v, 1)[:, None]
    l = l / len(pd.read_pickle(f))
    Q = np.column_stack([np.logaddexp(l[:, i], l[:, g6]) if CL[i] == 'G6' else l[:, i] for i in KP])
    return nm(Q)


if __name__ == '__main__':
    o = {}
    sp = [x.split('=') for x in sys.argv[2:]]
    for t in sys.argv[1].split(','):
        tr, te = load(t)[:2]
        lr = tr[tr.label != 'real']
        if not len(lr):
            continue
        ix = pd.MultiIndex.from_arrays(
            [['test'] * len(te) + ['L'] * len(lr), np.r_[te.row_id.values, lr.row_id.values]]
        )
        al = lambda R: (lambda X: X[~X.index.duplicated()].reindex(ix).values)(
            pd.DataFrame(R[t][1], index=R[t][0])
        )
        n = np.asarray(K[t]['n'], float)
        sh = np.maximum(n, 0.02 * n.sum())
        sh /= sh.sum()
        pr = np.maximum(np.r_[len(te) - n.sum(), n], 1e-3)
        W = nm(al(D_) + np.log(pr))
        W = np.exp(W)
        W2 = np.exp(nm(al(A)[:, 1:] + np.log(np.maximum(n, 1e-3)))) * W[:, 1:].sum(1)[:, None]
        lab = np.r_[['test'] * len(te), lr.label.astype(str).values]
        pres = np.maximum(np.asarray(K[t]['pres'], float), 0.02)
        for nme, e in sp:
            La = 0
            Ld = 0
            wa = wd = 0
            for x in e.split('+'):
                tag, w = x.split('*')
                Q = al(A) if tag == '@' else post(tag, t)
                if Q is None:
                    continue
                La = La + float(w) * nm(Q[:, 1:])
                wa += float(w)
                if not os.path.isdir(tag):
                    Ld = Ld + float(w) * (
                        (al(D_) if tag == '@' else Q)[:, 1:] - (al(D_) if tag == '@' else Q)[:, :1]
                    ).clip(-40, 40)
                    wd += float(w)
            if not wa:
                continue
            La = nm(La / wa)
            V = La + np.log(sh)
            LL = nm(V)
            syn = np.log((np.exp((Ld / wd).clip(-40, 40)) * pres).sum(1)) if wd else None
            for g in sorted(set(lr.label.astype(str))):
                j = int(g[1]) - 1
                if n[j] < 5:
                    continue
                pos = (lab == g).astype(float)
                wo = np.where(lab == 'test', W2.sum(1) - W2[:, j], (lab != g).astype(float))
                o[(t + ' ' + g, nme)] = (
                    wauc(V[:, j] - np.logaddexp.reduce(np.delete(V, j, 1), 1), pos, wo),
                    -LL[pos > 0][:, j].mean(),
                    wauc(syn, pos, np.where(lab == 'test', W[:, 0], 0)) if wd else np.nan,
                )
    S = pd.DataFrame(o, index=['att', 'll', 'det']).T
    c = [n for n, _ in sp]
    for k in ('att', 'det', 'll'):
        X = S[k].unstack()
        X = X[[x for x in c if x in X]]
        print(
            {
                'att': 'attribution AUC',
                'det': 'detection AUC',
                'll': 'log loss of the labelled rows among the generators',
            }[k]
        )
        if os.environ.get('PER', '1') == '1':
            print(X.round(4).to_string())
        print('mean', X.dropna().mean().round(4).to_dict(), len(X.dropna()))
