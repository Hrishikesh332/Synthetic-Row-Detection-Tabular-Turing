"""Compare a regenerated fit with the stored one: copies of every generator (rows_{A}p against rows_{B}p) and every feature group.   python out/refit_cmp.py TABLE FIT NEW OLD     NEW, OLD = folder suffix (zz, t) or a folder that holds unpacked job archives (fx_t, rows_tp, ..)"""

import sys, os, glob, pickle, numpy as np, pandas as pd, zstandard

t, k, a, b = sys.argv[1:5]
fo = lambda d, x: f'{x}/{d%"t"}' if '/' in x else d % x


def rd(f):
    if f.endswith('.npz'):
        z = np.load(f, allow_pickle=True)
        return {n: z[n] for n in z.files}
    raw = open(f, 'rb').read()
    try:
        return pickle.loads(raw)
    except Exception:
        return pickle.loads(zstandard.ZstdDecompressor().decompress(raw))


def cmp(x, y, path, out):
    if isinstance(x, dict) and isinstance(y, dict):
        for n in sorted(set(x) | set(y), key=str):
            if n not in x or n not in y:
                out.append((path + '/' + str(n), 'only in one', 0.0))
                continue
            cmp(x[n], y[n], path + '/' + str(n), out)
    elif (
        isinstance(x, (list, tuple))
        and isinstance(y, (list, tuple))
        and len(x) == len(y)
        and not all(np.isscalar(v) for v in x)
    ):
        for i, (u, v) in enumerate(zip(x, y)):
            cmp(u, v, f'{path}[{i}]', out)
    else:
        if isinstance(x, (pd.DataFrame, pd.Series)):
            x = x.values
        if isinstance(y, (pd.DataFrame, pd.Series)):
            y = y.values
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            out.append((path, f'shape {x.shape} against {y.shape}', 0.0))
            return
        if x.dtype.kind in 'fiub' and y.dtype.kind in 'fiub':
            x, y = x.astype(float), y.astype(float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            d = np.nanmax(np.abs(np.where(same, 0, x - y))) if x.size else 0.0
        else:
            same = np.asarray(
                pd.DataFrame(x.reshape(len(x), -1) if x.ndim else x.reshape(1, 1)).astype(str).values
                == pd.DataFrame(y.reshape(len(y), -1) if y.ndim else y.reshape(1, 1)).astype(str).values
            )
            d = float('nan')
        out.append(
            (
                path,
                'identical' if same.all() else f'equal share {same.mean():.4f} max abs difference {d:.3g}',
                float(same.mean()) if same.size else 1.0,
            )
        )


tot = []
for d in ['rows_%sp'] + [g + '_%s' for g in ('fx', 'coc', 'rel', 'raw', 'hp', 'sib', 'dgn', 'dg1', 'dg3')]:
    A = sorted(glob.glob(f'{fo(d,a)}/{t}_f{k}[._]*'))
    for f in A:
        g = f.replace(fo(d, a), fo(d, b), 1)
        if not os.path.exists(g):
            print(f'{d%"t"}: {os.path.basename(f)} has no stored partner')
            continue
        o = []
        cmp(rd(f), rd(g), '', o)
        bad = [x for x in o if x[1] != 'identical']
        tot += o
        print(
            f'{(d%"t"):9s} {os.path.basename(f):18s} parts {len(o):4d} identical {len(o)-len(bad):4d}'
            + (' | first differences: ' + '; '.join(f'{p} {m}' for p, m, _ in bad[:3]) if bad else '')
        )
print(
    f'all parts {len(tot)} identical {sum(x[1]=="identical" for x in tot)} mean equal share {np.mean([x[2] for x in tot]):.4f}'
)
