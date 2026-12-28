#!/bin/zsh
# trial build with a settings file and changes in the environment:   PWA=1.5 ./out/try.sh NAME SETTINGSFILE [WRITE]
cd . || exit 1
( . $2; ./out/bt.sh $1 $3 ); tail -${N:-4} out/$1.txt | cut -c1-220
