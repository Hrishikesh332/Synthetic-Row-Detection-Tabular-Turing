#!/bin/zsh
# settings of the final file sub_v27i: out/setN.sh (sub_v27h) plus
# - third estimate of the one real fit of the generators 3 and 8 with learned features (tiltnet.py, fitnet.py, out/tilt/n1_*); shares trees .15, additive prior model .15, learned features .45 = best ones of the full simulation (simnetA.py, simnetB.py, simgridn.py), confirmed by the label-free score and the labelled rows
export TDN=${TDN-n1} SG38=${SG38-3:.15+.15+.45,8:.15+.15+.45}
. out/setN.sh
