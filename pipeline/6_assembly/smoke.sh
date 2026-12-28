#!/bin/zsh
# the long way in small, about five minutes on a laptop: one simulated fit of table T14 (eight generators), every feature group, one scoring pass, short trainings of every model family
# run inside code/ after setup.sh:   ./out/smoke.sh      every line must show "code 0"; the models are far too small to be useful.  G9 (prod_argn4.py) needs its own environment and is left out here
. ./envx.sh; mkdir -p big/tmp big/rawnn big/rawnn14 out/g14 out/g14x out/raw9; export TMPDIR=$PWD/big/tmp EXACT=1 SEMP=out/preal_w2.pkl DEV=cpu XR=2000 MISSOK=1; GR=base,coc,rel,raw,hp,dgn,dg1,dg3,ari
r(){ local t0=$(date +%s) n=$1; shift; "$@" > out/smoke_$n.txt 2>&1; local c=$?; echo "$n code $c $(( $(date +%s)-t0 ))s | $(grep -v -i warn out/smoke_$n.txt | tail -1 | cut -c1-160)"; }
r fit env MECH=G6c=G6c,G6a=G6a,G8=G8L,G3=G3L,G7=G7,G2=G2,G1a=G1z,G4=G4e,G5=G5 ./macfit.sh 1250 T14 3 800
r export env FULL=1 SEM=1 WITHA=1 ROWSA=rows_tp SEMH=.4 $PY -W ignore cde_x.py export big/cdeq_r 1250 T14 G1a,G1b,G2,G3,G4,G5,G6a,G6c,G7,G8,G9 800 0 2
r arithmetic env W=2 $PY -W ignore arif.py big/cdeq_r ari_t T14 f1250
r pass ./out/xpass.sh T14 80 3
r network env HID=64 DROPH=0 ALLP=1 ENS=2 NF=1 HELDS=t S1=60 S2=240 L2=2e-3 SEED0=0 BS=256 $PY -W ignore fin3.py zz "t:f1250" "x:f80" $GR T14
r trees env LGFIN=3 CK=10 NUMBA_THREADING_LAYER=workqueue NBT=3 NUMBA_NUM_THREADS=3 DROPH=0 ALLP=1 NF=1 PMAX=12 $PY -W ignore lgm.py "zt:NTR=30" "t:f1250" "x:f80" $GR T14 3
r arrays $PY -W ignore rawnb.py T14 2
r reference $PY -W ignore rawfix.py T14 2
r match $PY -W ignore sbn.py T14 2
r corrected $PY -W ignore rawg14.py T14 2
r reference14 env RNNO=big/rawnn14 FORCE=1 $PY -W ignore rawfix.py T14 2
r plain env REF=1 NALL=1 XE=1 G7F=1 G6W=out/g6a_share.pkl RNND=big/rawnn14 STEPS=100 SEED=61 SIG=.35 PSH=.4 ROUT=out/rawnn_zz $PY -W ignore rawnn.py run T14
r pair env M=500 NR=50 $PY -W ignore g14f.py T14 1 2
r pair2 env M=500 SEEDS=1 $PY -W ignore g14x.py T14 1 2
r plaintrees env FITS=1 NR=30 $PY -W ignore raw9.py T14 1 2
echo finished
