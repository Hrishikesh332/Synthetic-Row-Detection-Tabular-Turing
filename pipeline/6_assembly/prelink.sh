#!/bin/zsh
# the big in-between files of a build are written to the SSD from the start (links without a target yet):   ./out/prelink.sh NAME
cd ./out || exit 1
S=../big/out_big; O=$1
for f in build21_{a24,d24}$O{r,1,d,a,2}.pkl build21_h24$O{1,2}.pkl compo3_{h24,w3}$O{1,2}.pkl build21_$O.pkl; do [ -e $f ] || [ -L $f ] || ln -s $S/$f $f; done
