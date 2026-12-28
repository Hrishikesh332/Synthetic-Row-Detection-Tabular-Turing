#!/bin/zsh
# learning curve on the strict hold-out: masked trees trained on 5, 10, 20 clean fits, and bigger trees on 20; judged on f519,f620,f621,f622     ./out/lcho.sh TABLES THREADS
cd .; . ./envx.sh; export CK=250,350 NUMBA_THREADING_LAYER=workqueue NBT=4 NUMBA_NUM_THREADS=8 EXACT=1 SEMP=out/preal_w2.pkl DEV=cpu DROPH=1 NF=4 NOSAVE=1
A=f500,f501,f502,f503,f504; B=$A,f505,f506,f507,f508,f600; C=$B,f601,f602,f603,f604,f605,f606,f607,f608,f609,f610
for T in ${(s:,:)1}; do G=base,coc,rel,raw,hp,sib,dgn,dg1; [ -e sib_ho/${T}_f519_a.pkl ] || G=${G/,sib/}
  $PY -W ignore lgm.py "lcC:NTR=700,LV=31,SBS=.3;lcD:NTR=900,LV=63,LRT=.1,SBS=.3,MCS=60" "ho:$C" "ho:f519,f620,f621,f622" $G $T $2 2>&1 | grep -v -i warn | tail -3 | cut -c1-200
  $PY -W ignore lgm.py "lcB:NTR=700,LV=31,SBS=.3" "ho:$B" "ho:f519,f620,f621,f622" $G $T $2 2>&1 | grep -v -i warn | tail -2 | cut -c1-200
  $PY -W ignore lgm.py "lcA:NTR=700,LV=31,SBS=.3" "ho:$A" "ho:f519,f620,f621,f622" $G $T $2 2>&1 | grep -v -i warn | tail -2 | cut -c1-200; done; echo "lcho done $(date -u +%H:%M:%S)"
