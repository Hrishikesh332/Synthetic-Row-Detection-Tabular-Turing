#!/bin/zsh
# check: the assembly of sub_v25a (newest model generation alone) from the stored model outputs gives the same file again
cd .; . ./envx.sh; H=T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29; t0=$(date +%s)
./var24.sh $H R9 6+7+8 g4t+g3t+g6t g4t:1,g3t:1,g6t:1,n6:.5,p6:.5,n7:1,p7:1,n8:2,p8:2
./final24b.sh R9 G3 $H R1 repro_tmp
WRITE=1 $PY -W ignore mix3.py repro_v25a "d24R1=1" "a24R1=1" w3R1 2>&1 | tail -1 | cut -c1-200
cmp ../submissions/sub_v25a.csv ../submissions/repro_v25a.csv && echo identical; echo "took $(( $(date +%s)-t0 ))s"
