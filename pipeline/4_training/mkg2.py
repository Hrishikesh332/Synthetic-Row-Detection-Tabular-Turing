"""trees (i9) and network (q9) with the corrected copies of generator 2 (folders *_tb): commands     python out/mkg2.py TABLE GROUPS THREADS   -> out/cmd_i9_T.sh, out/cmd_q9_T.sh"""

import sys, os, re, glob

t, G, TH = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
W = '.'
have = (
    lambda g, s, k: os.path.exists(f'{g}_{s}/{t}_f{k}_a.pkl')
    and os.path.getsize(f'{g}_{s}/{t}_f{k}_a.pkl') > 1000
)
K = sorted({int(re.search(r'_f(\d+)\.npz', f)[1]) for f in glob.glob(f'fx_tb/{t}_f*.npz') if '/._' not in f})
K = [k for k in K if all(have(g, s, k) for g in G if g != 'base' for s in ('t', 'tb'))]
K = sorted(K, key=lambda k: (not 1000 <= k <= 1012, k))
S = ';'.join(f't:f{k}' for k in K)
print(t, len(K), 'fits', K)
E = 'EXACT=1 SEMP=out/preal_w2.pkl SEMH=.4 HPR=out/preal_v27d2.pkl HCUT=.7 MISSOK=1 SPILL=big/spill'
EN = 'DEV=mps BS=256 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45'
c = f'cd {W}; {E} '
SK_ = 1008 if 'cdr' in G else 1013
n = len(K) * 9.2e3
s1 = int(min(3737, n / 75))
s2 = 4 * s1
open(f'out/cmd_i9_{t}.sh', 'w').write(
    c
    + f'G7F=1 LGFIN=3 SUPX=@g:G1a+G1b,@b:G2 SKIPG=t:400-499:G1a+G1b,t:{SK_}-1999:G1a+G1b CK=400,700 NUMBA_THREADING_LAYER=workqueue NBT={TH} NUMBA_NUM_THREADS={TH} DEV=cpu DROPH=0 ALLP=1 NF=4 PMAX=12 nice -n 4 python3 -W ignore lgm.py "i9:NTR=1000,LV=31,SBS=.35" "{S}" "x:f80,f81,f82,f83" {",".join(G)} {t} {TH}\n'
)
open(f'out/cmd_q9_{t}.sh', 'w').write(
    c
    + EN
    + f' SUPX=@g:G1a+G1b,@b:G2 SKIPG=t:400-499:G1a+G1b,t:{SK_}-1999:G1a+G1b HID=512 DROPH=0 ALLP=1 ENS=8 NF=4 HELDS=t S1={s1} S2={s2} L2=2e-3 SEED0=0 nice -n 3 python3 -W ignore fin3.py q9 "{S}" "x:f80,f81,f82,f83" {",".join(G)} {t}\nfor f in cv/q9a0_{t}.pkl cv/q9b0_{t}.pkl; do b=${{f:t}}; cp $f cv/q9A${{b#q9}}; done\n'
)
print('steps', s1, s2)
