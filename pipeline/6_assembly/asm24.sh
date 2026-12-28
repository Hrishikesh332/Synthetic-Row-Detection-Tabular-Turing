#!/bin/zsh
# posterior runs of the new networks: ./asm24.sh SUFFIX [TABLES]    -> out/build21_d24SUFFIX.pkl (detection), out/build21_a24SUFFIX.pkl (attribution); tables without new networks come from p22
cd .; . ./envx.sh; export EXACT=1 SEMP=out/preal_w2.pkl DROPH=0
D=("${(@f)$(python3 mk23.py det $2)}"); A=("${(@f)$(python3 mk23.py att $2)}")
$PY -W ignore ${POST:-post17.py} d24$1 p22 "${D[@]}" 2>&1 | grep -v -i warn | tail -3 | cut -c1-200 & $PY -W ignore ${POST:-post17.py} a24$1 p22 "${A[@]}" 2>&1 | grep -v -i warn | tail -3 | cut -c1-200 & wait
