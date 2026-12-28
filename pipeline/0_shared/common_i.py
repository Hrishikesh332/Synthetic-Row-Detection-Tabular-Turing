"""Shared loaders for the 2026-12-22 experiments (work_i)."""

import numpy as np, pandas as pd
from pathlib import Path
import os
from scipy.stats import norm


def _root():
    p = Path(__file__).resolve().parent.parent
    if (p / "sample_submission.csv").exists() or not os.path.exists("/kaggle"):
        return p
    import glob

    return Path(
        os.path.dirname(sorted(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True))[0])
    )


if int(np.__version__.split('.')[0]) < 2:
    import sys as _s, numpy.core as _nc, numpy.core.numeric as _nn, numpy.core.multiarray as _nm

    for _a, _b in (('numpy._core', _nc), ('numpy._core.numeric', _nn), ('numpy._core.multiarray', _nm)):
        _s.modules.setdefault(_a, _b)
ROOT = _root()
TABLES = [f"T{i:02d}" for i in range(1, 39)]
GENS = [f"G{i}" for i in range(1, 10)]


def load(t):
    tr = pd.read_csv(ROOT / f"train/{t}.csv")
    te = pd.read_csv(ROOT / f"test/{t}.csv")
    feats = [c for c in te.columns if c != "row_id"]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(tr[c])]
    cat = [c for c in feats if c not in num]
    return tr, te, feats, num, cat


def nscore(ref, x):
    r = np.sort(np.asarray(ref, float))
    lo = np.searchsorted(r, x, "left")
    hi = np.searchsorted(r, x, "right")
    return norm.ppf(np.clip((lo + hi + 1) / (2 * len(r) + 2), 1e-4, 1 - 1e-4))


if not hasattr(pd, '_plain_read_pickle'):
    import io as _io, re as _re

    pd._plain_read_pickle, pd._plain_to_pickle = pd.read_pickle, pd.to_pickle
    _FEAT = _re.compile(r'(^|/)(raw|cde|coc|rel|dgn|sib|sbc|gll|seg|stu|fxz)_[a-z0-9]+/[^/]+\.pkl(\.tmp)?$')

    def _rp(f, *a, **k):
        if isinstance(f, (str, os.PathLike)):
            with open(f, 'rb') as h:
                b = h.read(4)
            if b == b'\x28\xb5\x2f\xfd':
                import zstandard

                return pd._plain_read_pickle(
                    _io.BytesIO(zstandard.ZstdDecompressor().decompress(open(f, 'rb').read()))
                )
        return pd._plain_read_pickle(f, *a, **k)

    def _tp(o, f, *a, **k):
        if isinstance(f, (str, os.PathLike)) and _FEAT.search(str(f)):
            try:
                import zstandard
            except ImportError:
                return pd._plain_to_pickle(o, f, *a, **k)
            b = _io.BytesIO()
            pd._plain_to_pickle(o, b)
            g = str(f) + '.part'
            open(g, 'wb').write(zstandard.ZstdCompressor(level=3).compress(b.getvalue()))
            os.replace(g, f)
            return
        return pd._plain_to_pickle(o, f, *a, **k)

    pd.read_pickle, pd.to_pickle = _rp, _tp
