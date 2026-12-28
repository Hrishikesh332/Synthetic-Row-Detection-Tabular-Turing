"""settings of the plain-value network in the strict check:  python out/vcmp.py T33 _r4,_v1,..   AUC of every class against the rest, pairs, log loss after one fitted slope (first fit for the slope, others for the loss)"""

import sys, os, numpy as np
from sklearn.metrics import roc_auc_score as auc
from scipy.optimize import minimize_scalar

D = 'big/rawnn'
t = sys.argv[1]
z = np.load(f'{D}/{t}ho_f.npz', allow_pickle=True)
h = np.isin(z['F'], z['ev'])
y = z['y'][h].astype(int) - 1
F = z['F'][h]
W = (1 / np.bincount(y, minlength=9).clip(1))[y]
nm = lambda a: a - np.logaddexp.reduce(a, 1)[:, None]
on = [g for g in range(9) if (y == g).any()]
print('      1-4    4-6    5-6    6-7    3-7    7-8  | mean one against rest | log loss, slope')
R = {}
for tg in sys.argv[2].split(','):
    L = 0
    for a in tg.split('+'):
        f = f'out/rawnn_ho_{t}ho{a}.npz'
        if not os.path.exists(f):
            L = None
            break
        L = L + np.load(f)['L'].astype(float)
    if L is None:
        print(tg, '-')
        continue
    L = nm(L / len(tg.split('+')))
    p = lambda i, j: (
        auc(y[(y == i) | (y == j)] == i, (L[:, i] - L[:, j])[(y == i) | (y == j)])
        if (y == i).any() and (y == j).any()
        else np.nan
    )
    f = lambda b: -(W * nm(b * L)[np.arange(len(y)), y]).sum() / W.sum()
    b = minimize_scalar(f, bounds=(0.2, 1.6), method='bounded').x
    print(
        f'{tg:9s}',
        ' '.join(f'{p(i,j):.4f}' for i, j in ((0, 3), (3, 5), (4, 5), (5, 6), (2, 6), (6, 7))),
        '| %.4f'
        % np.mean(
            [auc(y == g, L[:, g] - np.logaddexp.reduce(np.delete(L, g, 1), 1), sample_weight=W) for g in on]
        ),
        '| %.4f %.2f' % (f(b), b),
    )
