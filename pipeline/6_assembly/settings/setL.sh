# settings of 28 Dec, second file: setK.sh (corrected copies of generator 2 in tables 8 and 27) plus r9 networks with every fit of the larger donor pool (attribution only), detection trees averaged over three trainings (out/dtr_k),
# composition of the four hard tables from 14 models with calibrated levels (out/msc2.py -> out/hardcomp.pkl), own weights in table 27 (models with the right split first)
export HARDC=${HARDC-out/hardcomp.pkl}
export XNEW=${XNEW-a9+c9+d9+s9+t9+u9+k9+m9+o9+q9+r9} G1NEW=${G1NEW-a9+c9+d9+s9+t9+k9+m9+o9+q9+r9+g9+h9+e9+e9s+x9+z9+j9+i9} NODET=${NODET-j9+k9+m9+r9} G2NEW=${G2NEW-T08=i9+q9,T27=i9+q9+r9}
export WB=${WB-c9:2,d9:2,s9:2,t9:2,e9:2,e9s:2,g9:2,x9:2,z9:2,y9:4,w9:20,u9:12,j9:14,k9:12,m9:6,i9:2,q9:2,r9:14} WNT=${WNT-T27:w9=8;u9=5;j9=8;k9=6;y9=2;i9=16;q9=10;r9=30}
. out/setK.sh
