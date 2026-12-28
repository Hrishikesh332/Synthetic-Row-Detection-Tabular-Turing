"""format and sanity check of a submission file against sample_submission.csv and the scored files: python fmtcheck.py FILE"""

import sys, numpy as np, pandas as pd
from common_i import ROOT, TABLES
from scipy.stats import spearmanr

f = sys.argv[1]
s = pd.read_csv(ROOT / 'sample_submission.csv')
x = pd.read_csv(f)
ok = lambda n, c: print(('ok   ' if c else 'FAIL ') + n)
ok('same columns', list(x.columns) == list(s.columns))
ok(f'same rows in the same order ({len(x)})', len(x) == len(s) and (x.row_id == s.row_id).all())
v = x.iloc[:, 1:].values
ok('no missing or infinite values', np.isfinite(v).all())
ok('all values between 0 and 1', (v >= 0).all() and (v <= 1).all())
ok('no constant column', (x.iloc[:, 1:].std() > 0).all())
ok(
    'many distinct values per column (min %d)' % x.iloc[:, 1:].nunique().min(),
    x.iloc[:, 1:].nunique().min() > 1000,
)
g = ROOT / 'submissions/sub_v19a.csv'
if g.exists():
    v = pd.read_csv(g)
    print(
        'rank correlation with sub_v19a over all rows:',
        {c: round(spearmanr(x[c], v[c])[0], 3) for c in x.columns[1:]},
    )
print('mean of synthetic %.3f, share above .5 %.3f' % (x.synthetic.mean(), (x.synthetic > 0.5).mean()))
