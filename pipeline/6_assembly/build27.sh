#!/bin/zsh
# submission from the new networks with the arithmetic features on top of the assembly K1 (sub_v25a)
# WB = extra weights in the blend tables, e.g. c9:2,d9:2 (WBD = other weights for their detection); WA = the same in the rule tables; T3A1, T3A2 = share of the trees in the attribution (rule tables, blend tables)
# ./out/build27.sh OUT RULETABLES BLENDTABLES [WRITE]      RULETABLES: complete rule, only the new models; BLENDTABLES: partial rule or none, new models lead in the detection, old ones join in the attribution
cd . || exit 1
. ./envx.sh
O=$1; A=$2; B=$3; t0=$(date +%s)
[ -n "$DONF" ] && export HW=0                                                             # hidden-donor evidence not inside the assembly but at the end (donfin.py)
X=a1+a2+a3+a4+a5+a6+b2+y3${XNEW:++$XNEW}; TR=g1+g2+g3+g4+g5+g6+h1+h2${TNEW:++$TNEW}; OLDN=n5+n6+n7; OLDP=p5+p6+p7
( . ./env24.sh; export NEWT="f2:$X,h2:$X,c2:$X,k2:$X,f3t:$TR" WNEW="g2:2,g4:2${WA:+,$WA}" T3D="all:${T3D1:-.2}" T3A="all:${T3A1:-.45}"; ./asm24.sh ${O}r $A > out/var_${O}r.txt 2>&1 )
./mrgq.sh ${O}r K1 $A ${O}1
S=${O}1
if [ -n "$B" ]; then
  ( . ./env24.sh; export NEWT="f2:$X,h2:$X,c2:$X,k2:$X,f3t:g4t+g3t+$TR" WNEW="g4t:.5,g3t:.25${WB:+,$WB}${WBD:+,$WBD}" T3D="all:${T3D2:-.15}" T3A="all:.4"; ./asm24.sh ${O}d $B > out/var_${O}d.txt 2>&1 )
  W=${OLDW2:-.5}
  ( . ./env24.sh; export NEWT="f2:$X+$OLDN,h2:$X+$OLDN,c2:$X+$OLDP,k2:$X+$OLDP,f3t:g4t+g3t+$TR" WNEW="g4t:2,n5:$((W/2)),n6:$W,n7:$W,p5:$((W/2)),p6:$W,p7:$W${WB:+,$WB}" T3D="all:.2" T3A="all:${T3A2:-.45}"; ./asm24.sh ${O}a $B > out/var_${O}a.txt 2>&1 )
  $PY -W ignore - <<PYEOF
import sys; sys.path.insert(0,'.'); import common_i, pandas as pd
A=dict(pd.read_pickle('out/build21_d24${O}1.pkl')); C=pd.read_pickle('out/build21_d24${O}d.pkl'); A.update({t:C[t] for t in '$B'.split(',')}); pd.to_pickle(A,'out/build21_d24${O}2.pkl')
A=dict(pd.read_pickle('out/build21_a24${O}1.pkl')); C=pd.read_pickle('out/build21_a24${O}a.pkl'); A.update({t:C[t] for t in '$B'.split(',')}); pd.to_pickle(A,'out/build21_a24${O}2.pkl')
PYEOF
  S=${O}2
fi
[ -n "$PRE14" ] && TPARTS=1+4+6 $PY -W ignore tiltfin.py a24$S                                            # PRE14=1: wrong copies corrected before models trained on right copies (plain-value networks, pair models) join
[ -n "$PLAIN" ] && $PY -W ignore addraw.py a24$S                                                     # plain-value trees (raw9.py, g14f.py) join the attribution
[ -n "$DTREE" ] && $PY -W ignore adddt.py d24$S ${DTCO:-w3sub_v27d2}                                   # detection trees (dtree.py): few rounds, real test rows as further examples
[ -n "$RDD" ] && $PY -W ignore addrd.py d24$S ${DTCO:-w3sub_v27d2}                                     # plain-value network with the class real (rawdetp.py), tables with 8 or more numbers
[ -n "$GRPF" ] && $PY -W ignore grpfin.py a24$S $GRPF                                                 # own weights of model groups in single tables (out/grpopt.py)
[ -n "$TILTF" ] && [ -n "$PRE14" ] && { $PY -W ignore tiltfin.py d24$S; TPARTS=38+q $PY -W ignore tiltfin.py a24$S; }
[ -n "$TILTF" ] && [ -z "$PRE14" ] && $PY -W ignore tiltfin.py d24$S a24$S                                                # corrections of the generators 3, 4, 8
[ -n "$DONF" ] && $PY -W ignore donfin.py d24$S a24$S ${DTCO:-w3sub_v27d2} $A${B:+,$B}
$PY -W ignore hyb.py d24$S a24$S h24$S
NTAB=${NTAB:-out/ntab27.pkl} EW=${EW:-8} $PY -W ignore compo3.py h24$S > out/compo_h24$S.txt 2>&1; tail -1 out/compo_h24$S.txt | cut -c1-200
$PY -W ignore - <<PYEOF
import sys; sys.path.insert(0,'.'); import common_i, pandas as pd, numpy as np
N=pd.read_pickle('out/compo3_h24$S.pkl'); K=dict(pd.read_pickle('out/compo3_w3K1.pkl')); R='$A'.split(','); B=[t for t in '$B'.split(',') if t]
for t in R: K[t]=N[t]                                                                            # sharp posterior: its own composition
for t in B:
    d=dict(N[t])
    for k in ('S','pres','n'): d[k]=(${CK1:-1}*np.asarray(K[t][k],float)+2*np.asarray(N[t][k],float))/(2+${CK1:-1})      # CK1 weight of the composition of the old run K1 (its copies of generator 1 were outdated)
    d['S']=float(d['S']); K[t]=d
pd.to_pickle(K,'out/compo3_w3$S.pkl'); print('pairs %.1f'%sum(K[t]['pres'].sum() for t in K))
PYEOF
[ -n "$COMPO4" ] && ./out/comp4.sh $O $S "$B"                                                   # at most seven generators, equal large ones, small ones at 30 rows (compo4.py)
$PY -W ignore out/labsub.py $A${B:+,$B} h24$S K1 $S 2>&1 | tail -40
if [ "$4" = WRITE ]; then WRITE=1 $PY -W ignore mix3.py $O "d24$S=1" "a24$S=1" w3$S 2>&1 | tail -1 | cut -c1-200; $PY -W ignore fmtcheck.py ../submissions/$O.csv; fi
echo "build27 $O took $(( $(date +%s)-t0 ))s"
