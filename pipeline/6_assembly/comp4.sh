#!/bin/zsh
# composition with the structure of the counts (compo4.py) for a build:   ./out/comp4.sh O S BLENDTABLES     -> out/compo3_w3{S}.pkl
# blend tables: mean of two runs, with the final detection and with the detection of the networks alone (stage d, before the detection trees), because the trees move the level of the real rows there
cd . || exit 1
. ./envx.sh
O=$1; S=$2; B=$3; export NTAB=${NTAB:-out/ntab27.pkl} OMP_NUM_THREADS=1 EW=${EW:-6}
OUTN=w4$S CH=6 $PY -W ignore compo4.py h24$S .6 40000 > out/compo_w4$S.txt 2>&1; tail -1 out/compo_w4$S.txt | cut -c1-200
[ -n "$B" ] && { $PY -W ignore hyb.py d24${O}d a24$S h24${S}q > /dev/null; TABS=$B OUTN=w4${S}q CH=6 $PY -W ignore compo4.py h24${S}q .6 60000 > out/compo_w4${S}q.txt 2>&1; }
$PY -W ignore - <<PYEOF
import pandas as pd, numpy as np, os
N=pd.read_pickle('out/compo3_w4$S.pkl'); f='out/compo3_w4${S}q.pkl'; Q=pd.read_pickle(f) if os.path.exists(f) else {}; K={}
for t in N:
    d=dict(N[t])
    if t in Q:
        for k in ('S','pres','n'): d[k]=(np.asarray(N[t][k],float)+np.asarray(Q[t][k],float))/2
        d['S']=float(d['S']); d['draws']=np.concatenate([N[t]['draws'][:300],Q[t]['draws'][:300]])
    K[t]=d
for h in [x for x in os.environ.get('HARDC','').split('+') if x]:                          # hard tables: composition from many models with calibrated levels (out/msc2.py, HCW = share, the rest from above)
    H,a=pd.read_pickle(h),float(os.environ.get('HCW',.85))
    for t in H:
        S_=float(K[t]['S']); w_=float(H[t].get('w',a)); n=np.asarray(H[t]['n'],float); K[t]=dict(K[t],pres=w_*np.asarray(H[t]['pres'],float)+(1-w_)*np.asarray(K[t]['pres'],float),n=w_*n*S_/n.sum()+(1-w_)*np.asarray(K[t]['n'],float)); Q.setdefault(t,1)
pd.to_pickle(K,'out/compo3_w3$S.pkl'); print('composition with the structure of the counts, pairs %.1f'%sum(K[t]['pres'].sum() for t in K),'| hard tables',' '.join(t+' '+'/'.join('%.2f'%x for x in K[t]['pres']) for t in Q))
PYEOF
