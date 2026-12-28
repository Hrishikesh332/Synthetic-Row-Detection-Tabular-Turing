"""Blend of finished runs with the composition of compo3.py: weights of the detection score = P(present), shares of the attribution score = expected rows.
python mix3.py OUT DETSPEC ATTSPEC COMPO     SPEC = RUN1=w,RUN2=w[;T17:RUN1=w,..]  ('=' as ATTSPEC: the same)   COMPO = run name of out/compo3_*.pkl     env FLD (.02) floor of P(present), FLA (.02) floor of the shares, WRITE=1"""

import sys
from build22 import *


def blend(R_, sp, t):
    s = [x.split('=') for x in spec_of(sp, t).split(',')]
    ix = R_[s[0][0]][t][0]
    L = 0
    n = 0
    for a, w in s:
        i2, l = R_[a][t][:2]
        l = pd.DataFrame(l, index=i2)
        l = l[~l.index.duplicated()].reindex(ix).values
        l = l - np.logaddexp.reduce(l, 1)[:, None]
        L = L + float(w) * l
        n += float(w)
    return ix, L / n


def att3(L, p, fl):
    s = np.maximum(p[1:], fl * p[1:].sum())
    s = s / s.sum()
    W = L[:, 1:] + np.log(s)
    return np.column_stack([W[:, j] - np.logaddexp.reduce(np.delete(W, j, 1), 1) for j in range(9)])


if __name__ == '__main__':
    out, sd, sa, co = sys.argv[1:5]
    sa = sd if sa == '=' else sa
    FD, FA = float(os.environ.get('FLD', 0.02)), float(os.environ.get('FLA', 0.02))
    al = {x.split('=')[0] for z in (sd, sa) for p in z.split(';') for x in p.split(':')[-1].split(',')}
    R_ = {a: pd.read_pickle(f'out/build21_{a}.pkl') for a in al}
    K = pd.read_pickle(f'out/compo3_{co}.pkl')
    O = {}
    for t in TABLES:
        ix, L = blend(R_, sd, t)
        i2, A = blend(R_, sa, t)
        assert ix.equals(i2)
        q = ix.get_level_values(0) == 'test'
        n = q.sum()
        k = K[t]
        p = np.r_[n - k['S'], k['n']] / n
        p = np.maximum(p, 1e-5)
        p /= p.sum()
        D = L - L[:, :1]
        syn = np.log((np.exp(D[:, 1:].clip(-40, 40)) * np.maximum(k['pres'], FD)).sum(1))
        W = L[q] + np.log(p)
        W = np.exp(W - np.logaddexp.reduce(W, 1)[:, None])
        O[t] = (ix, L, p, W, syn, att3(A, p, FA), np.zeros(len(ix)))
    pd.to_pickle(O, f'out/build21_{out}.pkl')
    d = pd.concat(
        [
            pd.DataFrame(
                np.column_stack([O[t][4], O[t][5]])[O[t][0].get_level_values(0) == 'test'],
                columns=['synthetic'] + GENS,
            ).assign(row_id=O[t][0].get_level_values(1).values[O[t][0].get_level_values(0) == 'test'])
            for t in TABLES
        ]
    )
    d.to_csv(f'out/subtmp/{out}.csv', index=False)
    N = sum(O[t][3].sum(0) for t in TABLES)
    print(out, 'rows per class', N.round(0).astype(int).tolist())
    if os.environ.get('WRITE'):
        write(O, out)
