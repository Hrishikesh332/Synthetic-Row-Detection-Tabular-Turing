"""plain-value detection (rawdetp.py: ten classes, class 10 = real) put into the detection posterior of an assembled run, after the detection trees (adddt.py): log odds synthetic : real = (1-a) * run + a * network, the network brought to the level and the spread of the run, the result to the spread of the run.
python addrd.py NAME COMPO      changes out/build21_{NAME}.pkl      env RDD folder(s) of the network (out/rawdet, 'a+b' = mean), RDW share a (.3), RDT own shares per table (T27:.4,..)"""

import os, sys
from common_i import *
from addraw import al

D_, W_ = os.environ.get('RDD', 'out/rawdet').split('+'), float(os.environ.get('RDW', '.3'))
WT = dict((x.split(':')[0], float(x.split(':')[1])) for x in os.environ.get('RDT', '').split(',') if x)
if __name__ == '__main__':
    f = f'out/build21_{sys.argv[1]}.pkl'
    A = dict(pd.read_pickle(f))
    K = pd.read_pickle(f'out/compo3_{sys.argv[2]}.pkl')
    o = []
    for t in list(A):
        ds = [d for d in D_ if os.path.exists(f'{d}/{t}.pkl')]
        a = WT.get(t, W_)
        if not ds or a <= 0:
            continue
        ix, L = A[t][0], np.asarray(A[t][1], float).copy()
        pr = np.maximum(np.asarray(K[t]['pres'], float), 0.02)
        new = 0
        k = ix.get_level_values(0).values == 'test'
        for d in ds:
            R = pd.read_pickle(f'{d}/{t}.pkl')
            q = al(R, t, ix)
            assert (q >= 0).all(), t
            l = R['L'].astype(float)[q]
            new = new + np.log((np.exp((l[:, :9] - l[:, 9:]).clip(-30, 30)) * pr).sum(1)) / len(ds)
        old = np.log((np.exp((L[:, 1:] - L[:, :1]).clip(-40, 40)) * pr).sum(1))
        n_ = (new - new[k].mean()) / new[k].std()
        o_ = (old - old[k].mean()) / old[k].std()
        s = (1 - a) * o_ + a * n_
        s = (s - s[k].mean()) / s[k].std()
        S = old[k].mean() + s * old[k].std()
        L[:, 0] += old - S
        A[t] = (ix, L, *A[t][2:])
        o.append(f'{t} (corr {np.corrcoef(o_[k],n_[k])[0,1]:.2f})')
    os.path.islink(f) and os.unlink(f)
    pd.to_pickle(A, f)
    print('plain-value detection in', len(o), 'tables:', ' '.join(o))
