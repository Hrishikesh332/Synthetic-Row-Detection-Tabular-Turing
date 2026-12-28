#!/bin/zsh
# out/nnpick.py with the settings of the final file:   ./out/nnpick.sh OLD NEW OUT.pkl
cd . || exit 1
. ./envx.sh; set -a; . out/setN.sh; set +a; export PAIRW=$W14N PAIRS=$W14NS G14Z=${G14Z:-out/g14n1}
$PY -W ignore out/nnpick.py ${COMPO:-w3t28q92} sub_v27g2 ${MAINRUN:-t28q82} $1 $2 $3 2>&1 | cut -c1-300
