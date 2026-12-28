"""rows of the cheap generators (1, 2, 4, 5, 7) from any number of independent fits: every fit uses its own random fit set of the hidden size, drawn from the donor rows B.   rows_(t,seed,m,B,h,feats,num,cat,which)"""

import os

os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
os.environ.setdefault('VOTES', 'votes8.pkl')
import numpy as np, pandas as pd, prod


def rows_(t, seed, m, B, h, feats, num, cat, which=('G1', 'G2', 'G4', 'G5'), leafs=(20, 30)):
    from tabturing.copies.grids import table_grids, round_to_grid

    rs = np.random.RandomState(seed)
    A = B.iloc[rs.permutation(len(B))[:h]].reset_index(drop=True)
    o = {}
    G = table_grids(t)
    for g in which:
        if g == 'G1':
            from g1pert import pert

            o[g] = round_to_grid(
                pert(A[feats], num, cat, m, rs, w=float(rs.uniform(0.045, 0.05)), shape='g', eps=0.2)[feats],
                num,
                cat,
                G,
            )[feats]
        elif g == 'G4':
            from seqs import seq

            o[g] = round_to_grid(
                seq(A[feats], num, cat, m, rs, order='rand', leaf=int(rs.choice(leafs)), enc='onehot')[feats],
                num,
                cat,
                G,
            )[feats]
        else:
            f0 = prod.fitset
            prod.fitset = lambda t_, k_, full=True: (A, None, None, h)
            try:
                o[g] = prod.make(g, t, 5000000 + seed, 0, m)[feats]
            finally:
                prod.fitset = f0
    return o
