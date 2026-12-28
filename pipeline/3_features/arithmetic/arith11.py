"""T11: same hidden list as T05 (sizes f18 smallest, f11 third largest, f16 second largest, f19 90 % quantile, f20 largest; f12 total; gaps: f22 largest, f09 standard deviation, f06 sum, f08/3 day changes; N >= 7).  Rules and columns: see arith05.py"""

import importlib

_m = importlib.import_module(__name__.rsplit('.', 1)[0] + '.arith05' if '.' in __name__ else 'arith05')


def feats(R, D):
    return _m.feats(R, D, 'T11')
