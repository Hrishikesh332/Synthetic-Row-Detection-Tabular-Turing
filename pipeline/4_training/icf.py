"""TabICL detector (real against the mixture of the generators) on the splits of fin.py: context = nr distinct released real rows and ns synthetic rows drawn with the probability that their generator occurs in the table, nf features by gain.
python icf.py TAG TRAINSPEC EVALSPEC GROUPS TABLES NR:NS:NF:REP      -> sv/{TAG}{i}_{t}.pkl {split: (sources, blown, log ratio synthetic/real, None, None)} for every evaluation group i     only complete training splits are used"""

import sys
from rx import *
from fin import has_
from icg import gain, icl
import icb

CO = pd.read_pickle('out/compo3_w2.pkl')


def rows2(t, TR, EV, G):
    M, Y, ID, EX, ES, N0 = [], [], [], [], [], None
    hid = set(halves(t, 0, False)[2].row_id)
    for part, L_ in (('tr', TR), ('ev', EV)):
        for sf, k in L_:
            f_, g_, ms = part_(sf, G)
            if part == 'tr' and (ms or not has_(t, k, f_, g_)):
                continue
            X, names, src, bl = xblk(t, key(k), g_, f_)
            N0 = N0 or names
            X = align(X, names, N0).astype(np.float32)
            src = np.asarray(src).astype(str)
            if part == 'ev':
                q = ~np.char.startswith(src, 'o_') & (src != 'R') & (src != 'A')
                EX.append(X[q])
                ES.append((sf, key(k), src[q], bl[q]))
                continue
            tn = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                [any(a.startswith(d) for d in DROP) for a in src]
            )
            ra = halves(t, int(str(k).lstrip('f')), str(k)[0] == 'f')[0].row_id.values
            ra = (
                np.array([x for x in ra if x not in hid])
                if str(k)[0] == 'f' and os.environ.get('DROPH') == '1'
                else ra
            )
            a_ = src[tn] == 'A'
            id_ = np.full(tn.sum(), '', dtype=object)
            na_ = int(a_.sum())
            assert na_ <= len(ra) or t in ('T17', 'T36'), (t, sf, k, na_, len(ra))
            id_[a_] = np.r_[
                ra.astype(object), np.array([f'xv{j}' for j in range(max(na_ - len(ra), 0))], dtype=object)
            ][:na_]
            M.append(X[tn])
            Y.append(np.array([CL.index(cl_of(a, b).replace('G6b', 'G6')) for a, b in zip(src[tn], bl[tn])]))
            ID.append(id_)
    return np.concatenate(M), np.concatenate(Y), np.concatenate(ID), EX, ES, N0


if __name__ == '__main__':
    tag, TR, EG, G, T = (
        sys.argv[1],
        spec(sys.argv[2]),
        [spec(x) for x in sys.argv[3].split('|')],
        sys.argv[4].split(','),
        sys.argv[5].split(','),
    )
    nr, ns, nf, rep = map(int, sys.argv[6].split(':'))
    for t in T:
        if os.path.exists(f'sv/{tag}{len(EG)-1}_{t}.pkl'):
            continue
        t0 = time.time()
        EV = list(dict.fromkeys(sum(EG, [])))
        M, y, ids, EX, ES, N0 = rows2(t, TR, EV, G)
        c = CO[t]
        pr = np.r_[1.0, np.maximum(c['pres'], 0.03)]
        cnt = np.bincount(y, minlength=10)
        sy = np.where(y > 0)[0]
        re_ = np.where(y == 0)[0]
        wp = (pr / pr[1:].sum())[y[sy]] / cnt[y[sy]]
        wp /= wp.sum()
        idx = np.r_[sy, re_]
        b = np.r_[np.ones(len(sy), int), np.zeros(len(re_), int)]
        keep = gain(M[idx], b, np.r_[wp, np.full(len(re_), 1 / len(re_))])[:nf]
        med = np.nan_to_num(np.nanmedian(M[idx][:, keep], 0))
        f = lambda X: np.where(np.isfinite(X[:, keep]), X[:, keep], med).astype(np.float32)
        Z = [np.zeros(len(x)) for x in EX]
        EQ = [f(x) for x in EX]
        t1 = time.time()
        for i in range(rep):
            rs = np.random.RandomState(300 + i)
            P_ = rs.choice(sy, min(ns, (wp > 0).sum()), replace=False, p=wp)
            a = rs.permutation(re_)
            a = a[np.unique(ids[a], return_index=True)[1]]
            N_ = rs.permutation(a)[:nr]
            pm = rs.permutation(nf)
            Xc = np.concatenate([f(M[P_]), f(M[N_])])[:, pm]
            yc = np.r_[np.ones(len(P_), int), np.zeros(len(N_), int)]
            for z, v in zip(Z, icl(Xc, yc, [q[:, pm] for q in EQ], i)):
                z += v / rep
        Q = {(sf, str(k)): (s_, b_, z) for (sf, k, s_, b_), z in zip(ES, Z)}
        for i, E_ in enumerate(EG):
            R = {}
            for sf, k in E_:
                R.setdefault(key(k), []).append(Q[(sf, str(key(k)))])
            pd.to_pickle(
                {
                    k: (v[0][0], v[0][1], np.mean([z for _, _, z in v], 0).astype(np.float32), None, None)
                    for k, v in R.items()
                },
                f'sv/{tag}{i}_{t}.pkl',
            )
        print(
            t,
            tag,
            M.shape,
            'real rows in the context',
            len(N_),
            'cde among the features',
            sum('cde' in str(N0[j]) or '__all_' in str(N0[j]) for j in keep),
            'prepare %.0fs run %.0fs' % (t1 - t0, time.time() - t1),
            flush=True,
        )
