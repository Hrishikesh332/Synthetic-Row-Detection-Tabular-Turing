"""Helpers on the kernels of dgf.py: encoded reference and rows, log density ratios of every column for a given visiting order"""

import sys

sys.path.insert(0, '.')
from dgf import *


class Prep:
    def __init__(s, XR, XQ, isn, mb=64):
        XR, XQ = np.asarray(XR, float), np.asarray(XQ, float)
        n, d = XQ.shape
        m0 = len(XR)
        s.n, s.d, s.m0 = n, d, m0
        s.isn = isn
        s.UR, s.UQ = np.zeros((m0, d)), np.zeros((n, d))
        s.MG = np.ones((n, d, 2))
        EB, EQ, NBN, FC = [], [], [], []
        s.YR, s.YQ, s.KL = [], [], []
        for j in range(d):
            if isn[j]:
                v = np.sort(XR[:, j])
                us = np.unique(v)
                s.UR[:, j], s.UQ[:, j] = ranks(v, XR[:, j]), ranks(v, XQ[:, j])
                su = np.sort(s.UR[:, j])
                for w, h in enumerate(HW):
                    s.MG[:, j, w] = (
                        np.searchsorted(su, s.UQ[:, j] + h + 1e-12, 'right')
                        - np.searchsorted(su, s.UQ[:, j] - h - 1e-12, 'left')
                    ) / m0 + 1e-3
                if len(us) > mb:
                    c = np.unique(np.quantile(v, np.linspace(0, 1, mb + 1)[1:-1], method='higher'))
                    nx = np.searchsorted(us, c, 'right')
                    c = (c + us[np.minimum(nx, len(us) - 1)]) / 2
                    c = c[c < us[-1]]
                else:
                    c = (us[1:] + us[:-1]) / 2
                EB.append(np.searchsorted(c, XR[:, j], 'left')[:, None])
                EQ.append(np.searchsorted(c, XQ[:, j], 'left')[:, None])
                NBN += [len(c) + 1]
                FC += [j]
                mu, sd = XR[:, j].mean(), XR[:, j].std() + 1e-9
                s.YR.append((XR[:, j] - mu) / sd)
                s.YQ.append(np.zeros(n, np.int64))
                s.KL.append(1)
            else:
                lv = np.unique(np.r_[XR[:, j], XQ[:, j]])
                L = len(lv)
                a, b = np.searchsorted(lv, XR[:, j]), np.searchsorted(lv, XQ[:, j])
                EB.append(np.eye(L, dtype=np.uint8)[a])
                EQ.append(np.eye(L, dtype=np.uint8)[b])
                NBN += [2] * L
                FC += [j] * L
                s.MG[:, j] = ((np.bincount(a, minlength=L) + 0.5) / (m0 + 0.5 * L))[b][:, None]
                s.YR.append(a.astype(float))
                s.YQ.append(b.astype(np.int64))
                s.KL.append(L)
        s.EB, s.EQ = np.hstack(EB).astype(np.uint8), np.hstack(EQ).astype(np.uint8)
        s.NBN = np.array(NBN, np.int64)
        s.FC = np.array(FC)

    def col(s, j, pre, m, rs, NB=6, NC=3, TR=14, leafs=(10, 12, 14), l20=20, kn=None):
        """log ratios (n x 2) of column j given the columns pre under 1, y, 4"""
        wk = WK if kn is None else np.ones(kn) / kn
        R = {k: np.zeros((s.n, 2)) for k in '1y4'}
        column(
            int(rs.randint(1 << 30)),
            s.EB,
            s.EQ,
            s.NBN,
            np.where(np.isin(s.FC, pre))[0],
            bool(s.isn[j]),
            s.YR[j],
            s.UR[:, j].copy(),
            s.UQ[:, j].copy(),
            s.YQ[j],
            s.KL[j],
            m,
            NB,
            NC,
            TR,
            np.array(leafs),
            l20,
            wk,
            HW,
            R['1'],
            R['y'],
            R['4'],
        )
        return {k: LG((1 - EPS) * R[k] / s.MG[:, j] + EPS) for k in R}

    def order(s, o, m, rs, **kw):
        C = {k: np.zeros((s.n, s.d, 2)) for k in '1y4'}
        for q in range(1, s.d):
            r = s.col(o[q], o[:q], m, rs, **kw)
            for k in C:
                C[k][:, o[q]] = r[k]
        return C
