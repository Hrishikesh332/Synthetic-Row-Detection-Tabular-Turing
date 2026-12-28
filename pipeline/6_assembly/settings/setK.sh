# settings of 28 Dec, second file: setJ.sh plus corrected copies of generator 2 in tables 8 and 27 (new column splits, votes9.pkl): i9 trees, q9 networks, plain-value networks rawnn_k1; the odds of generator 2 in these tables come only from them (post28.py)
export DTR=${DTR-out/dtr_k}
export POST=${POST-post28.py} G2NEW=${G2NEW-T08=i9+q9,T27=i9+q9} RAWN=${RAWN-out/rawnn_k1}
export XNEW=${XNEW-a9+c9+d9+s9+t9+u9+k9+m9+o9+q9} TNEW=${TNEW-g9+h9+e9+e9s+x9+y9+z9+w9+j9+i9} G1NEW=${G1NEW-a9+c9+d9+s9+t9+k9+m9+o9+q9+g9+h9+e9+e9s+x9+z9+j9+i9}
export WB=${WB-c9:2,d9:2,s9:2,t9:2,e9:2,e9s:2,g9:2,x9:2,z9:2,y9:4,w9:20,u9:12,j9:14,k9:12,m9:6,i9:2,q9:2} WBD=${WBD-w9:2,u9:2,y9:2,i9:2,q9:2} WA=${WA-x9:1,z9:2,y9:2,w9:10,u9:10,k9:5,o9:8,i9:1.5,q9:1}
. out/setJ.sh
