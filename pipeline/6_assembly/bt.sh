#!/bin/zsh
# test build with everything that exists now:  ./out/bt.sh NAME [WRITE]
cd . || exit 1
export PLAIN=${PLAIN-1}
./out/prelink.sh $1
PWA=${PWA:-.33} PWDT=${PWDT:-.33} PWAT=${PWAT:-0} PWDTT=${PWDTT:-0} XNEW=${XNEW:-a9+c9+d9+s9+t9} TNEW=${TNEW:-g9+h9+e9+e9s} POST=${POST:-post27.py} G1NEW=${G1NEW:-a9+c9+d9+s9+t9+g9+h9+e9+e9s} WB=${WB:-c9:2,d9:2,s9:2,t9:2,e9:2,e9s:2,g9:2} T3D1=${T3D1:-.65} T3A1=${T3A1:-.45} T3D2=${T3D2:-.5} MAXSWAP=6200 MINFREE=8 MINDISK=${MINDISKB:-250} SLOT=${BSLOT:-cpu} TMPDIR=big/tmp ./safe2.sh ./out/build27.sh $1 ${LA:-T22,T34,T17,T28,T08,T20,T21,T31,T26,T09,T38,T13,T16,T03,T32,T14,T19,T04,T33,T24,T18,T29,T12,T35,T01,T37,T10,T05,T11,T15,T30,T25,T07} ${LB:-T23,T06,T36,T27} $2 > out/$1.txt 2>&1
./out/tidy27.sh
