# settings of sub_v27f (first file of 28 Dec): setF.sh (sub_v27e) with the composition of at most seven generators (compo4.py), the plain-value mixture rawnn_i2 (rawnn_f3; T24, T10 with the long trainings) and its share per table fitted with out/shr.py (label-free score, penalty 40)
export RAWN=${RAWN-out/rawnn_i2} COMPO4=${COMPO4-1}
export N3T=${N3T-T17=.87:0:.13,T38=.65:0:.4,T22+T27+T29+T33=.7:0:.3,T30=.65:0:.37,T37=.55:0:.47,T32=.93:0:.1,T25+T08+T26=.62:0:.41,T15+T19=.57:0:.46,T24+T20=.52:0:.51,T07=.37:0:.66,T36=.86:0:.15,T03=.76:0:.27} W14N=${W14N-.1:.4:.7} W14NS=${W14NS-.2:.3:.6}
. out/setF.sh
