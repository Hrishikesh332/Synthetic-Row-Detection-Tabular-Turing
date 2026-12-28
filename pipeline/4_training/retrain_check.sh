#!/bin/zsh
# check: retrain one network from scratch on the laptop (command from manifest/trainings.json, new tag so nothing is overwritten) and compare its outputs with the stored ones.   ./out/retrain_check.sh T12 n7 r7
cd .; . ./envx.sh; T=$1; TAG=$2; NEW=$3; t0=$(date +%s)
export EXACT=1 SEMP=out/preal_w2.pkl DEV=mps MISSOK=1 BS=256 NOSAVE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.45 SPILL=big/spill
C=$(python3 -c "import json; c=json.load(open('../reproduce/manifest/trainings.json'))['fit $TAG $T']['command']; print(c.replace('fin3.py $TAG ','fin3.py $NEW ').replace('python -W','nice -n 3 $PY -W'))")
[ -e cv/${NEW}bp_$T.pkl ] || eval "$C" 2>&1 | grep -v -i warn | tail -2 | cut -c1-200
$PY -W ignore out/retrain_cmp.py $T ${TAG}A $NEW 2>&1 | grep -v -i warn
echo "took $(( $(date +%s)-t0 ))s"
