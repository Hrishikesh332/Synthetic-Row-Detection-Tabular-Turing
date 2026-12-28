"""python dgf_in.py DIR OUT      results of dgf.py / k_dgf.py (DIR/**/{table}_{fit}.npz) -> OUT/{table}_{fit}_a.pkl (feature group dgp; rows without densities are empty)"""

import sys, glob, os, numpy as np, pandas as pd

d, o = sys.argv[1], sys.argv[2]
os.makedirs(o, exist_ok=True)
n = 0
for f in sorted(glob.glob(f'{d}/**/T*_f*.npz', recursive=True)):
    if '.tmp' in f or os.path.basename(f)[:2] == '._':
        continue
    g = f'{o}/{os.path.basename(f)[:-4]}_a.pkl'
    if os.path.exists(g) and os.path.getmtime(g) > os.path.getmtime(f):
        continue
    z = np.load(f)
    s = z['src'].astype(str)
    sc = z['sc']
    W = np.full((len(sc), len(z['names'])), np.nan, np.float32)
    W[sc] = z['F']
    F = pd.DataFrame(W, columns=[str(c) for c in z['names']])
    pd.to_pickle({a: F[s == a].reset_index(drop=True) for a in dict.fromkeys(s)}, g)
    n += 1
print('files', n)
