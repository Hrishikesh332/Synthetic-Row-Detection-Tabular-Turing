#!/bin/zsh
# assembly variants for some tables:  ./var24.sh TABLES NAME NETS TREES WNEW [NAME NETS TREES WNEW ..]    NETS e.g. 7 or 6+7+8 (n and p networks), TREES e.g. g4t+g3t    -> runs d24NAME, a24NAME
cd .; T=$1; shift
while [ $# -ge 4 ]; do ( . ./env24.sh; N=$1; h=$(echo $2 | sed 's/^/n/; s/+/+n/g'); k=$(echo $2 | sed 's/^/p/; s/+/+p/g'); export NEWT="f2:$h,h2:$h,c2:$k,k2:$k,f3t:$3" WNEW="$4"; ./asm24.sh $N $T > out/var_$N.txt 2>&1; tail -1 out/var_$N.txt | cut -c1-150 ); shift 4; done
