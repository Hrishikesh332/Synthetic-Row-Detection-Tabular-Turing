#!/bin/zsh
# file from retrained tables + the complete earlier assembly:  ./final24b.sh NEW BASE TABLES OUT OUTNAME [WRITE]    (NEW = runs d24NEW, a24NEW made by var24.sh for TABLES; OUT = name of the complete run)
cd .; . ./envx.sh; S=$4; O=$5
$PY -W ignore mrg.py $1 $2 $3 $S || exit 1; $PY -W ignore hyb.py d24$S a24$S h24$S
EW=${EW:-8} $PY -W ignore compo3.py h24$S > out/compo_h24$S.txt 2>&1; tail -1 out/compo_h24$S.txt | cut -c1-200
$PY compavg.py w3$S w2=1 h24$S=1 | tail -1 | cut -c1-200
if [ "$6" = WRITE ]; then export WRITE=1; fi; $PY -W ignore mix3.py $O "u3=1,d24F=1.5,d24$S=6" "u3=1,a24F=1.5,a24$S=6" w3$S 2>&1 | tail -1 | cut -c1-300; [ "$6" = WRITE ] && $PY -W ignore fmtcheck.py ../submissions/$O.csv
echo "final $S done $(date -u +%H:%M:%S)"
