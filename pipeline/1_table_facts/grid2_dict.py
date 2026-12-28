"""out/grid2.pkl = {table: {column: (offset, step) or None}} from the table that grid2.py writes (out/grid2_tab.pkl).   python out/grid2_dict.py [WRITE]   (without WRITE: only compare with the stored file)"""

import sys, pandas as pd

D = pd.read_pickle('out/grid2_tab.pkl')
G = {
    t: {r.c: (None if pd.isna(r.step) else (r.a, r.step)) for r in g.itertuples()} for t, g in D.groupby('t')
}
if len(sys.argv) > 1 and sys.argv[1] == 'WRITE':
    pd.to_pickle(G, 'out/grid2.pkl')
    print('written', len(G), 'tables')
else:
    O = pd.read_pickle('out/grid2.pkl')
    n = sum(len(v) for v in G.values())
    same = sum(O.get(t, {}).get(c, 'x') == v for t in G for c, v in G[t].items())
    print('columns', n, '| identical to the stored file', same, '| tables', len(G), len(O))
