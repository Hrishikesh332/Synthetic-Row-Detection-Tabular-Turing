#!/bin/zsh
# scoring passes (test and labelled rows only) f84-f87 with the cleaner reference (prod.semp), every group the current models use -> folders *_x        ./out/xpass.sh TABLES KS WORKERS
cd . || exit 1
. ./envx.sh
TT=$1; KS=$2; W=$3; D=big; L=$D/xlog_${LANE:-X}; mkdir -p $L; T0=$(date +%s)
export EXACT=1 FULL=1 SEMP=out/preal_w2.pkl SEMH=.4 SEM=1 WITHA=1 MISSOK=2 SMALL=1 FX=fx_x COC=coc_x REL=rel_x DGN=dgn_x HP=hp_x SIB=sib_x DG1=dg1_x DG3=dg3_x ROWSA=rows_none B4=24 B7=6 NNEW=800 NOLD=0 OLD=o_G3_tvr,o_G4_n20,o_G7_arf,o_G8_bw3 VREF=1 TMPDIR=$D/tmp
R=T36,T23,T06,T13,T03,T16,T31,T26,T21,T12,T33,T22,T24,T17,T09; F=T05,T11,T38,T15,T32,T35,T10,T37,T02,T18,T19,T28,T20; H=T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29
pk(){ local o=(); for a in ${(s:,:)2}; do [[ ",$1," = *",$a,"* ]] && o+=$a; done; echo ${(j:,:)o}; }
j(){ local a=$(date +%s) n=$1; shift; nice -n 4 $PY -W ignore "$@" > $L/$n.txt 2>&1; local r=$?; echo -n " $n $(( $(date +%s)-a ))s"; [ $r != 0 ] && echo " CODE $r $(grep -v -i warn $L/$n.txt | tail -2 | cut -c1-250)"; }
j feat feat.py $KS $W $TT; j cooc cooc.py $KS $W $TT; j rel2 rel2.py $KS $W $TT; j rawf rawf.py raw_x $KS $W $TT; j heapf heapf.py $KS $W $TT; j dgen dgen.py $KS $W $TT; j dgen1 dgen1.py $KS $W $TT
[ -n "$(pk $R $TT)" ] && j sibr sibr.py $KS $W $(pk $R $TT); [ -n "$(pk $F $TT)" ] && j sibf sibf.py $KS $W $(pk $F $TT); [ -n "$(pk $H $TT)" ] && j dgen3 dgen3.py $KS $W $(pk $H $TT)
for t in ${(s:,:)TT}; do
  ( [ $t = T17 ] || unset VREF; MISSOK=1 nice -n 4 $PY -W ignore cde_x.py export $D/cdeq_x2 $KS $t G2 800 0 $W 2>&1 | grep -v missing | tail -1 | cut -c1-160 )
  ( export OMP_NUM_THREADS=1 W=$W; [[ ,T06,T17,T23,T27,T30, = *,$t,* ]] && export ARIS=v; nice -n 4 $PY -W ignore arif.py $D/cdeq_x2 ari_x $t f${KS//,/,f} 2>&1 | tail -1 | cut -c1-200 )
done
echo " | x $KS $TT done in $(( $(date +%s)-T0 ))s $(date -u +%H:%M:%S)"; for t in ${(s:,:)TT}; do echo -n "$t "; for k in ${(s:,:)KS}; do n=0; for g in fx coc rel raw hp sib dgn dg1 dg3 ari; do ls ${g}_x/${t}_f${k}* > /dev/null 2>&1 && n=$((n+1)); done; echo -n "f$k:$n "; done; echo; done
