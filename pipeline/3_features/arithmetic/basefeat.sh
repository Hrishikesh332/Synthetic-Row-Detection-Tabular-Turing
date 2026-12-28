#!/bin/zsh
# base feature groups for simulated fits whose rows are in rows_tp (same steps as macfit.sh without the simulation), then the arithmetic features:   ./out/basefeat.sh KS TABLES WORKERS      env SX folder ending (t), NOARI=1      stop: touch out/stop_basefeat
cd . || exit 1
. ./envx.sh
KS=$1; TT=$2; W=$3; S=${SX:-t}; T0=$(date +%s); LG=big/rmac/bf_$$; mkdir -p $LG
export EXACT=1 SEMP=out/preal_w2.pkl VOTES=votes8.pkl MILD=0 LOKY_MAX_CPU_COUNT=16 TMPDIR=big/tmp OMP_NUM_THREADS=1
j(){ local a=$(date +%s) n=$1; shift; nice -n 8 $PY -W ignore "$@" > $LG/$n.txt 2>&1; local r=$?; echo -n " $n $(( $(date +%s)-a ))s"; [ $r != 0 ] && echo " CODE $r $(grep -v -i warn $LG/$n.txt | tail -2 | cut -c1-200)"; }
export FULL=1 SEMH=.4 SEM=1 WITHA=1 MISSOK=2 SMALL=1 FX=fx_$S COC=coc_$S REL=rel_$S DGN=dgn_$S HP=hp_$S SIB=sib_$S DG1=dg1_$S DG3=dg3_$S ROWSA=rows_tp B4=24 B7=6 NNEW=${NNEW:-800} NOLD=0 OLD=o_G3_tvr,o_G4_n20,o_G7_arf,o_G8_bw3
R=T36,T23,T06,T13,T03,T16,T31,T26,T21,T12,T33,T22,T24,T17,T09; F=T05,T11,T38,T15,T32,T35,T10,T37,T02,T18,T19,T28,T20; H=T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29
pk(){ local o=(); for a in ${(s:,:)2}; do [[ ",$1," = *",$a,"* ]] && o+=$a; done; echo ${(j:,:)o}; }
X=$(pk T17,T36 $TT); Y=$(for a in ${(s:,:)TT}; do [[ $a = T17 || $a = T36 ]] || echo -n "$a,"; done); Y=${Y%,}
for G in "$Y|" "$X|1"; do T=${G%|*}; [ -z "$T" ] && continue; [ -n "${G#*|}" ] && export VREF=1 XV=1 || unset VREF XV
 j feat feat.py $KS $W $T; j cooc cooc.py $KS $W $T; j rel2 rel2.py $KS $W $T; j rawf rawf.py raw_$S $KS $W $T; j heapf heapf.py $KS $W $T; j dgen dgen.py $KS $W $T; j dgen1 dgen1.py $KS $W $T
 [ -n "$(pk $R $T)" ] && j sibr sibr.py $KS $W $(pk $R $T); [ -n "$(pk $F $T)" ] && j sibf sibf.py $KS $W $(pk $F $T); [ -n "$(pk $H $T)" ] && j dgen3 dgen3.py $KS $W $(pk $H $T); done
echo " | $KS $TT done in $(( $(date +%s)-T0 ))s $(date -u +%H:%M:%S)"
