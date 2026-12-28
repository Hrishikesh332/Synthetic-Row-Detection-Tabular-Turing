#!/bin/zsh
# new simulated fits on the Mac with every feature group (macfit.sh: rows of G1 with the corrected mechanism, G2-G8, features; then the arithmetic features):   ./out/night.sh TABLES FIRST LAST BLOCK WORKERS       stop: touch out/stop_night
cd . || exit 1
. ./envx.sh
TT=$1; A=$2; Z=$3; B=$4; W=$5; D=big; LG=out/night.log
export MECH=G6c=G6c,G6a=G6a,G8=G8L,G3=G3L,G7=G7,G2=G2,G1a=G1z,G4=G4e,G5=G5 TMPDIR=$D/tmp
for t in ${(s:,:)TT}; do for f in rel_c/S_${t}*.pkl(N); do cp -n $f rel_t/ 2>/dev/null; done; done
for ((a=A; a<=Z; a+=B)); do
  [ -e out/stop_night ] && break
  K=$(python3 -c "print(','.join(str(k) for k in range($a,min($a+$B,$Z+1))))"); FK=f${K//,/,f}; t0=$(date +%s)
  SLOT=none MAXSWAP=6200 MINFREE=8 MINDISK=450 ./safe2.sh ./macfit.sh $K $TT $W 800 >> $LG 2>&1
  for t in ${(s:,:)TT}; do
    ( export EXACT=1 FULL=1 SEMP=out/preal_w2.pkl SEM=1 WITHA=1 MISSOK=1 ROWSA=rows_tp SEMH=.4 OMP_NUM_THREADS=1; [ $t = T17 ] && export VREF=1 XV=1; nice -n 8 $PY -W ignore cde_x.py export $D/cdeq_r $K $t G1a,G1b,G2,G3,G4,G5,G6a,G6c,G7,G8,G9 800 0 $W 2>&1 | grep -v missing | tail -1 | cut -c1-160 >> $LG )
    ( export OMP_NUM_THREADS=1 W=$W; [[ ,T06,T17,T23,T27,T30, = *,$t,* ]] && export ARIS=v; nice -n 8 $PY -W ignore arif.py $D/cdeq_r ari_t $t $FK > out/night_ari_$t.txt 2>&1 )
  done
  echo "block $K done in $(( $(date +%s)-t0 ))s: fits with all groups $(for t in ${(s:,:)TT}; do echo -n "$t $(ls ari_t/ | grep -c -E "^${t}_f(2[2-9][0-9]|1[4-5][0-9][0-9])_") "; done) $(date -u +%H:%M:%S)" | tee -a $LG
done
