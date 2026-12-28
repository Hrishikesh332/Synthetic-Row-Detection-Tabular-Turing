#!/bin/zsh
# corrections of the generators 3 and 8 for the final file (out/tilt/f1..f4 = trees, fp = learned prior), estimated on the posterior of a trial build WITHOUT such corrections       ./out/mktilt.sh BASERUN COMPO
#   all tables: one step from the same posterior (tilt.py with four fold splits, tiltp.py), as in the full simulation that chose the shares (out/simgrid.py)
#   T32: the posterior misses about 40 of the 82 rows of generator 8 (count rule), so the prior correction is iterated (EMI=30) and the trees start from the posterior with the prior correction (out/t32base.py)
cd . || exit 1
. ./envx.sh
export OMP_NUM_THREADS=1 TMPDIR=big/tmp
A=T01; for i in {2..38}; do A=$A,T$(printf %02d $i); done
NSPL=4 KAP=1 $PY -W ignore tiltp.py $A $1 $2 3,8 4 fp > out/tilt_fp.log 2>&1 &
for s in 1 2; do TSEED=$s $PY -W ignore tilt.py $A $1 $2 3,8 3 f$s > out/tilt_f$s.log 2>&1 & done; wait
for s in 3 4; do TSEED=$s $PY -W ignore tilt.py $A $1 $2 3,8 5 f$s > out/tilt_f$s.log 2>&1 & done; wait
EMI=30 KAP=1 NSPL=4 $PY -W ignore tiltp.py T32 $1 $2 3,8 1 fp >> out/tilt_fp.log 2>&1
$PY -W ignore out/t32base.py $1 fp T32 ${1}t32
for s in 1 2 3 4; do TSEED=$s $PY -W ignore tilt.py T32 ${1}t32 $2 3,8 1 f$s >> out/tilt_f$s.log 2>&1 & done; wait
ls out/tilt | sed 's/_T.*//' | sort | uniq -c | grep -E " f[1-4p]$"
