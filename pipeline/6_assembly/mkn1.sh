#!/bin/zsh
# plain-value mixture of the final file: old networks with the corrections for generators 1, 4, 6 (rawnn_k1c = fixnn.py) and the networks trained on the right copies (n8k, second seed n8b), weights per table group        ./out/mkn1.sh OUT
# T09 more of the new networks, T20 and T24 more of the old ones (label-free score out/usc.py)
# long trainings (24,000 steps, out/rawnn_n24, out/n24cpu.sh) only where the label-free score and the labelled rows agree (out/nnpick.sh, out/lablen.py); shorter trainings (1,500 and 3,000 steps) are worse on the labelled rows
cd . || exit 1
. ./envx.sh
$PY -W ignore nnmix.py $1 out/rawnn_k1c:${K1:-.3} out/rawnn_n8k:${K2:-.35} out/rawnn_n8b:${K3:-.35} 2>&1 | tail -1
TABS=T09 $PY -W ignore nnmix.py $1 out/rawnn_k1c:.1 out/rawnn_n8k:.45 out/rawnn_n8b:.45 2>&1 | tail -1
TABS=T20,T24 $PY -W ignore nnmix.py $1 out/rawnn_k1c:.7 out/rawnn_n8k:.3 2>&1 | tail -1
[ -n "$LONG" ] || exit 0
TABS=T24 $PY -W ignore nnmix.py $1 out/rawnn_k1c:.2 out/rawnn_n8k:.1 out/rawnn_n24:.7 2>&1 | tail -1
TABS=T15 $PY -W ignore nnmix.py $1 out/rawnn_k1c:.13 out/rawnn_n8k:.16 out/rawnn_n8b:.16 out/rawnn_n24:.55 2>&1 | tail -1
TABS=T10,T14,T27 $PY -W ignore nnmix.py $1 out/rawnn_k1c:.15 out/rawnn_n8k:.175 out/rawnn_n8b:.175 out/rawnn_n24:.5 2>&1 | tail -1
