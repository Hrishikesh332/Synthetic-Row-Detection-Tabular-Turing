import sys

sys.path.insert(0, '.')
sys.path.insert(0, 'research/r1')
from common_i import *


def wauc(s, w1, w0):
    s = np.asarray(s, float)
    o = np.argsort(s, kind='stable')
    s = s[o]
    w1 = np.asarray(w1, float)[o]
    w0 = np.asarray(w0, float)[o]
    u, ix = np.unique(s, return_inverse=True)
    a = np.bincount(ix, w1)
    b = np.bincount(ix, w0)
    c = np.cumsum(b) - b / 2
    return (a * c).sum() / (a.sum() * b.sum())


_B = None


def BB():
    global _B
    if _B is None:
        _B = pd.read_pickle('out/build21_h24K1.pkl')
    return _B


class Tab:
    """one table: train real R, labelled L, test Q, posterior P (test rows), det score S and attribution scores G for test rows (q) and labelled rows (l)"""

    def __init__(s, t):
        s.t = t
        s.tr, s.te, s.F, s.num, s.cat = load(t)
        b = BB()[t]
        ix = b[0]
        part = ix.get_level_values(0).values
        rid = ix.get_level_values(1).values
        q = part == 'test'
        l = part == 'L'
        s.R = s.tr[s.tr.label == 'real'].reset_index(drop=True)
        s.Q = s.te.set_index('row_id').loc[rid[q]].reset_index()
        s.L = (
            s.tr.set_index('row_id').loc[rid[l]].reset_index()
            if l.any()
            else s.tr[s.tr.label != 'real'].iloc[:0]
        )
        s.P = np.asarray(b[3])
        s.Sq = np.asarray(b[4])[q]
        s.Sl = np.asarray(b[4])[l]
        s.Gq = np.asarray(b[5])[q]
        s.Gl = np.asarray(b[5])[l]
        s.lab = s.L.label.values.astype(str) if len(s.L) else np.array([], str)
