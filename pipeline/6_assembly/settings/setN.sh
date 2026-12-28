# settings of the final file (28 Dec): setM.sh (sub_v27g) with
# - the wrong copies of the generators 1, 4 and 6 corrected before the models trained on right copies join (PRE14=1): plain-value networks out/rawnn_n3 (LONG=1 ./out/mkn1.sh out/rawnn_n3) and pair models G1-G4 out/g14n1 (fix14.py); share of the two kinds of generator 6 per table (W6, out/g6a_share2.pkl = out/g6a_share.pkl without the tables T05 T08 T10 T14 T22 T30, where the copies of generator 6 blow up and the share cannot be measured)
# - composition of table 32 by the count rule (out/hardcomp2.pkl: generator 8 has 82 rows, not 20; out/t32em.py)
# - corrections for the one real fit of the generators 3 and 8, estimated again on this version (out/mktilt.sh): trees (f1-f4) + learned prior (fp); shares SG38 = nearly the best ones of the full simulation (out/simdev2.py) and not worse than trees alone on the labelled rows (out/labpt.py); none for other generators (WQ=0)
# - weights of model groups in five tables (out/grpopt2.pkl, out/grpopt.py) and a larger share of the pair models G1-G4 (W14N, W14NS), both chosen with the label-free score and checked on the labelled rows
export PRE14=${PRE14-1} W6=${W6-1} RAWN=${RAWN-out/rawnn_n3} W6F=${W6F-out/g6a_share2.pkl} GRPF=${GRPF-out/grpopt2.pkl} W14N=${W14N-.1:.2:.9} W14NS=${W14NS-.2:.2:.7} HARDC=${HARDC-out/hardcomp2.pkl} TDIR=${TDIR-f1+f2+f3+f4} TDP=${TDP-fp} W38=${W38-.5} WP=${WP-.2} SG38=${SG38-3:.3+.2,8:.5+.2} WQ=${WQ-0}
. out/setM.sh
export G14D=${G14DN-out/g14n1}
export FLA=${FLA-.002}                                       # share given to absent generators inside the attribution scores (mix3.py; .02 before the count rule was known), out/floors.py
