#!/bin/zsh
# learned part of the corrections of the generators 3 and 8 (out/tilt/n1_*, used by out/setO.sh) and the simulation that chose the shares       ./out/mktiltn.sh          (about 20 minutes with a graphics chip)
#   base = trial build with the settings of out/setN.sh WITHOUT corrections of these two generators; T32: 30 rounds, because the first posterior misses many of its rows of generator 8
cd . || exit 1
. ./envx.sh
export TMPDIR=big/tmp OMP_NUM_THREADS=2
A=T01; for i in {2..38}; do A=$A,T$(printf %02d $i); done
W38=0 WP=0 ./out/try.sh nb0 out/setN.sh
NSPL=4 EMI=4 KN=2,1 $PY -W ignore tiltnet.py $A nb02 w3nb02 n1 > out/tilt_n1.log 2>&1
[ -n "$SIM" ] || exit 0
mkdir -p big/simt
NF=4 THR=2 $PY -W ignore simtilt2.py $A 4 v1
NF=4 THR=2 $PY -W ignore simnetA.py $A 4
$PY -W ignore simnetB.py run $A b1
$PY -W ignore simgridn.py b1 w3sub_v27h2
