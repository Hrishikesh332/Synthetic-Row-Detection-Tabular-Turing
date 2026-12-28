#!/bin/zsh
# night of 27/28 Dec: complete fits (all nine generators, every processor feature) with the larger pool of donors on Kaggle processors, private jobs, the costliest tables first (f260-f299 where the Mac makes f220-f259); a job is pushed as soon as one of the five places is free
# nohup ./out/pushnight.sh &       log out/pushnight.log      stop: touch out/stop_push
cd . || exit 1
. ./envx.sh
F=(arfx.py cde.py cde_prod.py cde_q.py cde_x.py common_i.py cooc.py ctg1.py ddpm3.py dgen.py dgen1.py dgen3.py exactn.py exmap.py feat.py fit.py g1alt.py g1pert.py grid2.pkl heapf.py hid2.py hypo.py mkex.py mlpf.py ntab.pkl nx.py packx.py pool.py prod.py prod_argn4.py rare.py rawf.py rel.py rel2.py rfam.py semi.py seqs.py seqz.py sibf.py sibr.py sm.py snapg.py tvlib.py votes8.pkl xrows.py out/preal_v27e2i.pkl)
for J in "n0 T06,T23,T36,T27 f260-f299 29500" "n1 T31,T25,T32,T15 f220-f259 29500" "n2 T13,T03,T37,T16 f220-f259 29500" "n3 T26,T38,T28,T07 f220-f259 29500" "n6 T17,T14,T30 f260-f299 20000" "n4 T08,T20,T33,T29 f220-f259 18000"; do
  w=(${=J}); K=tt-pool-$w[1]
  while true; do
    [ -e out/stop_push ] && exit
    [ "$(date -u +%H)" -ge 9 ] && [ "$(date -u +%H)" -lt 21 ] && { echo "$(date -u +%H:%M:%S) $K too late, not pushed" >> out/pushnight.log; exit }
    o=$(perl -e 'alarm 200; exec @ARGV' $PY kpush.py $K k_tpu.py --datasets KAGGLE_USER/tt-code-q --files $F --env SEMPN=preal_v27e2i.pkl KS=$w[3] TAB=$w[2] NNEW=800 BUDGET=$w[4] GROUP=2 G1F=4 VOTES=votes8.pkl "MECH=G6c=G6c,G6a=G6a,G8=G8L,G3=G3L,G7=G7,G2=G2,G1a=G1z,G4=G4e,G5=G5" 2>&1 | tail -1 | cut -c1-200)
    echo "$(date -u +%H:%M:%S) $K $w[2] $w[3] | $o" >> out/pushnight.log
    [[ "$o" = *"successfully pushed"* ]] && break
    sleep 240
  done
done
