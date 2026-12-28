"""python cdr_in.py DIR OUT      results of k_cdr.py (DIR/**/F_{table}_{fit}.npz) -> OUT/{table}_{fit}_a.pkl (feature group cdr; third argument s = group cds, context with the rows of related tables; names differ from the group cde: rk = normal-score scale, rw = raw scale with the large context)"""

import sys, glob, os, numpy as np, pandas as pd

d, o = sys.argv[1], sys.argv[2]
q = sys.argv[3] if len(sys.argv) > 3 else 'r'
os.makedirs(o, exist_ok=True)
n = 0
for f in sorted(glob.glob(f'{d}/**/F_T*.npz', recursive=True)):
    if '.tmp' in f or os.path.basename(f)[:2] == '._':
        continue
    b = os.path.basename(f)[2:-4]
    g = f'{o}/{b}_a.pkl'
    if os.path.exists(g) and os.path.getmtime(g) > os.path.getmtime(f):
        continue
    z = np.load(f)
    nm = [
        str(c)
        .replace('__all_', f'__{q}k_')
        .replace('__raw_', f'__{q}w_')
        .replace('cde_all', f'cdr_{q}k')
        .replace('cde_raw', f'cdr_{q}w')
        for c in z['names']
    ]
    F = pd.DataFrame(z['F'], columns=nm)
    s = z['src'].astype(str)
    pd.to_pickle({a: F[s == a].reset_index(drop=True) for a in dict.fromkeys(s)}, g)
    n += 1
print('files', n)
