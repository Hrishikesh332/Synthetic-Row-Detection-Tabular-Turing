#!/bin/zsh
# new fits on the Mac with all generators except G9 (it runs on Linux only; its class is masked in the training), all processor features, same steps as the cloud job k_tpu.py -> folders *_t.
# ./macfit.sh KS TABLES WORKERS [NNEW 800]      KS without f, e.g. 1600,1601
cd .; . ./envx.sh; KS=$1; TT=$2; W=$3; NN=${4:-800}; S=${SFX:-t}; TMPR=big/rmac$LANE; mkdir -p $TMPR; T0=$(date +%s)
export EXACT=1 OUTD=$TMPR ROWS=$TMPR SEMP=out/preal_w2.pkl VOTES=votes8.pkl G1F=4 N=$((NN+20)) N6=$((NN+20)) NFIT= MILD=0 LOKY_MAX_CPU_COUNT=16
M=${MECH:-G6c=G6c,G6a=G6a,G8=G8L,G3=G3L,G7d=G7d,G7=G7,G2=G2,G1a=G1n,G1b=G1y,G4=G4e,G5=G5}
j(){ local a=$(date +%s) n=$1; shift; nice -n 8 $PY -W ignore "$@" > $TMPR/log_$n.txt 2>&1; local r=$?; echo -n " $n $(( $(date +%s)-a ))s"; [ $r != 0 ] && echo " CODE $r $(grep -v -i warn $TMPR/log_$n.txt | tail -2 | cut -c1-200)"; }
j copies mkex.py "$KS 1" $W $M $TT; grep -o "files.*" $TMPR/log_copies.txt | tail -1; j pack packx.py $TMPR rows_${S}p "$KS 1" $TT $W
export FULL=1 SEMH=.4 SEM=1 WITHA=1 MISSOK=2 SMALL=1 FX=fx_$S COC=coc_$S REL=rel_$S DGN=dgn_$S HP=hp_$S SIB=sib_$S DG1=dg1_$S DG3=dg3_$S ROWSA=rows_${S}p B4=24 B7=6 NNEW=$NN NOLD=0 OLD=o_G3_tvr,o_G4_n20,o_G7_arf,o_G8_bw3
R=T36,T23,T06,T13,T03,T16,T31,T26,T21,T12,T33,T22,T24,T17,T09; F=T05,T11,T38,T15,T32,T35,T10,T37,T02,T18,T19,T28,T20; H=T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29
pk(){ local o=(); for a in ${(s:,:)2}; do [[ ",$1," = *",$a,"* ]] && o+=$a; done; echo ${(j:,:)o}; }
X=$(pk T17,T36 $TT); Y=$(for a in ${(s:,:)TT}; do [[ $a = T17 || $a = T36 ]] || echo -n "$a,"; done); Y=${Y%,}
for G in "$Y|" "$X|1"; do T=${G%|*}; [ -z "$T" ] && continue; [ -n "${G#*|}" ] && export VREF=1 XV=1 || unset VREF XV
 j feat feat.py $KS $W $T; j cooc cooc.py $KS $W $T; j rel2 rel2.py $KS $W $T; j rawf rawf.py raw_$S $KS $W $T; j heapf heapf.py $KS $W $T; j dgen dgen.py $KS $W $T; j dgen1 dgen1.py $KS $W $T
 [ -n "$(pk $R $T)" ] && j sibr sibr.py $KS $W $(pk $R $T); [ -n "$(pk $F $T)" ] && j sibf sibf.py $KS $W $(pk $F $T); [ -n "$(pk $H $T)" ] && j dgen3 dgen3.py $KS $W $(pk $H $T); done
for k in ${(s:,:)KS}; do find $TMPR -name "*_f$k.parquet" -delete; done; echo " | $KS $TT done in $(( $(date +%s)-T0 ))s $(date -u +%H:%M:%S)"
