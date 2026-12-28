#!/bin/zsh
# TabICL detector for the final networks.   MODE=A|B ./q_icf.sh TABLES TAG GROUPS [NR:NS:NF:REP]     A: every real row -> sv/{TAG}A0 (passes f80..); B: held-out rows stay out -> sv/{TAG}B0 (splits 2,3), sv/{TAG}B1 (passes)
cd .; . ./envx.sh; export EXACT=1 SEMP=out/preal_w2.pkl PYTORCH_MPS_HIGH_WATERMARK_RATIO=${HI:-0.6} PYTORCH_MPS_LOW_WATERMARK_RATIO=${LO:-0.45}; MODE=${MODE:-B}
for T in ${(s:,:)1}; do G=$3; [ -e sib_x/${T}_f80_a.pkl ] || G=${G/,sib/}; [ -e dg3_x/${T}_f80_a.pkl ] || G=${G/,dg3/}
  TR=$($PY parts.py $T $G); EB="q:2,3|x:f80,f81"; [ $T = T17 ] && EB="w:2,3|x:f80,f81"; [ $T = T36 ] && EB="w:2,3|x:f80,f81"; [[ $G == *cde* && ! -e cde_q/${T}_3_a.pkl && ! -e cde_w/${T}_3_a.pkl ]] && EB=${EB/2,3/2}
  [ $MODE = B ] && DROPH=1 $PY -W ignore icf.py ${2}B "$TR" "$EB" $G $T ${4:-1500:3000:50:2} 2>&1 | grep -v -i warn | tail -2 | cut -c1-200
  [ $MODE = A ] && DROPH=0 $PY -W ignore icf.py ${2}A "$TR" "${EB#*|}" $G $T ${4:-1500:3000:50:2} 2>&1 | grep -v -i warn | tail -2 | cut -c1-200
done
echo "icf $2 $MODE done $(date -u +%H:%M:%S)"
