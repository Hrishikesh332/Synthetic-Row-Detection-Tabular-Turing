#!/bin/zsh
# long training of the plain-value networks on the processor (second and third lane next to the graphics chip):   ./out/n24cpu.sh SLOT TABLES..      stop file out/stop_n24
cd . || exit 1
. ./envx.sh; S=$1; shift; export TMPDIR=big/tmp OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 TNT=4 DEV=cpu REF=1 NALL=1 XE=1 G7F=1 G6W=out/g6a_share.pkl RNND=big/rawnn14 STEPS=24000 SEED=63 SIG=.35 PSH=.4 ROUT=out/rawnn_n24
for t in "$@"; do
  [ -e out/stop_n24 ] && break; [ -e out/rawnn_n24/$t.pkl ] && continue; t0=$(date +%s)
  SLOT=$S MAXSWAP=6200 MINFREE=8 MINDISK=450 nice -n 4 ./safe2.sh $PY -W ignore rawnn.py run $t >> out/rawnn_all.txt 2>&1
  echo "cpu $t $(( $(date +%s)-t0 ))s $(date -u +%H:%M:%S)" >> out/n24cpu.log
done
