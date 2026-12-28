#!/bin/zsh
# out/nnopt.py with the settings of the final file:   ./out/nnopt.sh START FOLDER,FOLDER,.. OUT.pkl [TABLES|all] [WORKERS]
cd . || exit 1
. ./envx.sh; set -a; . out/setN.sh; set +a; export PAIRW=$W14N PAIRS=$W14NS G14Z=${G14Z:-out/g14n1} OMP_NUM_THREADS=1
$PY -W ignore out/nnopt.py ${COMPO:-w3t28q92} sub_v27g2 ${MAINRUN:-t28q82} $1 $2 $3 ${4:-all} ${5:-5} 2>&1 | cut -c1-420
