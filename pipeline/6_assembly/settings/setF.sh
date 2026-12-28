# settings of sub_v27e (27 Dec, second file): setE.sh plus the models trained on fits with the larger pool of donors (j9 trees, k9 and m9 networks: attribution only), o9 networks (all fits of tables with 83 to 190), averages rawnn_f2 of the plain-value networks and weights per group of tables
export CK1=${CK1-0} DTREE=1 DTW=${DTW-.7} T3A1=${T3A1-.8} T3A2=${T3A2-.6} PLAIN=${PLAIN-1} G14D=out/g14+out/g14x RAWN=${RAWN-out/rawnn_f2} BSLOT=none
export N3=${N3-.45:0:.6} N3S=${N3S-.78:0:.22} N3T=${N3T-T17=.87:0:.13,T22+T27+T29+T30+T33+T37=.6:0:.35,T38=.55:0:.6} W14N=${W14N-.1:.5:.6} W14NS=${W14NS-.4:.3:.4}
export XNEW=${XNEW-a9+c9+d9+s9+t9+u9+k9+m9+o9} TNEW=${TNEW-g9+h9+e9+e9s+x9+y9+z9+w9+j9} G1NEW=${G1NEW-a9+c9+d9+s9+t9+k9+m9+o9+g9+h9+e9+e9s+x9+z9+j9} NODET=${NODET-j9+k9+m9}
export WB=${WB-c9:2,d9:2,s9:2,t9:2,e9:2,e9s:2,g9:2,x9:2,z9:2,y9:4,w9:20,u9:12,j9:14,k9:12,m9:6} WBD=${WBD-w9:2,u9:2,y9:2} WA=${WA-x9:1,z9:2,y9:2,w9:10,u9:10,k9:5,o9:8}
