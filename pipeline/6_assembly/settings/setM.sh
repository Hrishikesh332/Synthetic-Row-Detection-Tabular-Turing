# settings of 28 Dec, second file (sub_v27g): setL.sh plus the last corrections: own weights of model groups in six tables (out/grpopt.pkl) and the corrections of single generators (tiltfin.py): generator 1 with the right rank noise (out/g1llr.py), generator 4 with ordered category codes (out/g4ev.py, weights out/g4w.pkl), the peculiarities of the one real fit of generators 3 and 8 (tilt.py, s1-s4), a small share for 5 and 9 (q1-q5); the networks r9 only in the four hardest tables
export GRPF=${GRPF-out/grpopt.pkl} TILTF=${TILTF-1} W1=${W1-1} T1=${T1-g1n} W4=${W4-1} W4F=${W4F-out/g4w.pkl} W38=${W38-.5} TDIR=${TDIR-s1+s2+s3+s4} T4=${T4-f} WQ=${WQ-.2} TDQ=${TDQ-q1+q2+q3+q4+q5} GQ=${GQ-5,9}
export WA=${WA-x9:1,z9:2,y9:2,w9:10,u9:10,k9:5,o9:8,i9:1.5,q9:1,r9:0}
. out/setL.sh
