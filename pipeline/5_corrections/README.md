# Corrections

Corrections fitted on unlabelled test rows: wrong copies, the single real fit of TVAE and CTGAN, weights of model groups.

| File | Purpose |
|---|---|
| `fitnet.py` | learned features for the per-fit corrections of the generators 3 and 8 (28 Dec).  A network with a narrow last layer learns from the plain values of … |
| `fix14.py` | pair models G1-G4 trained on the old copies (g14f.py, g14x.py before 28 Dec 11:30): the corrections of the two generators as for the finished … |
| `fixnn.py` | plain-value networks trained on the old copies of generators 1, 4 and 6: the same corrections as for the finished posterior (tiltfin.py, … |
| `g1llr.py` | Correction for generator 1: my copies were made with rank noise of sd .045-.05, the test rows and the labelled rows say about .036 (out/g4ev.py, sets … |
| `g4ev.py` | Evidence in the unlabelled synthetic test rows for other settings of generator 4: LR_i = p(x/variant)/p(x/current copies) from multi-class trees over … |
| `g6mix.py` | generator 6: share a of the first recipe (G6a) per table from the unlabelled test rows (posterior mean, flat prior), and the log ratio of the … |
| `grpw.py` | Should a group of models weigh more in the finished attribution of single tables?  finished + lam*(group - finished), label-free score over the … |
| `mktilt.sh` | corrections of the generators 3 and 8 for the final file (out/tilt/f1..f4 = trees, fp = learned prior), estimated on the posterior of a trial build … |
| `mktiltn.sh` | learned part of the corrections of the generators 3 and 8 (out/tilt/n1_*, used by out/setO.sh) and the simulation that chose the shares |
| `msc2.py` | Which generators are present in the hard tables?  Every model has a small error of its level per generator.  Step 1: on the tables whose counts are … |
| `nnsel.py` | plain-value networks of one table: label-free score (out/usc.py, all and pres) of the finished mixture for several mixtures of the networks, with … |
| `simcomb.py` | combinations of the stored corrections of simtilt2.py |
| `simdev.py` | best shares of the per-fit corrections, split by the size of the true deviation of the simulated fit (likelihood gain of its own rows under the … |
| `simgridn.py` | shares of the three per-fit corrections (trees, additive prior model, learned features) of the generators 3 and 8 in the simulation |
| `simnetA.py` | first part of the simulation of learned features for the per-fit corrections (simnetB.py): base model, pseudo test rows and evaluation rows exactly … |
| `simnetB.py` | second part of the simulation: corrections with learned features (fitnet.py) for the pseudo-real fits of simnetA.py, compared with the corrections in … |
| `simtilt.py` | Full simulation of the fit-specific corrections (tilt.py, tiltp.py): one of my own simulated fits plays the real fit of the table.  Base model = … |
| `simtilt2.py` | simtilt.py for the generators 3 and 8 only, with everything stored for later combinations: corrections of tilt.py (tree) and tiltp.py (prior, several … |
| `t32em.py` | T32 breaks the count rule (generator 8 about 20 rows, generator 9 about 180; the rule wants 82 and 124).  EM for the one real fit of generator 8 … |
| `tilt.py` | Every generator was fitted once per table, so all its rows share the peculiarities of this one fit (generator 8: whole columns are shifted by up to … |
| `tiltnet.py` | Fit-specific correction of the generators 3 and 8 with LEARNED features (fitnet.py): a network learns from the plain values which of my simulated … |
| `tiltp.py` | Fit-specific correction of a generator with a LEARNED prior.  Every generator was fitted once per table; its density is the average density of my … |
