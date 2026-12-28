# Assembly

Blend of all models, generator mix of each test table and the final scores.

| File | Purpose |
|---|---|
| `adddt.py` | detection trees of dtree.py put into the detection posterior of an assembled run: the log likelihood of the class 'real' is moved so that the log … |
| `addraw.py` | plain-value trees put into the attribution posterior of an assembled run: raw9.py (which generator; tables with many number columns) and g14f.py … |
| `addrd.py` | plain-value detection (rawdetp.py: ten classes, class 10 = real) put into the detection posterior of an assembled run, after the detection trees … |
| `asm24.sh` | posterior runs of the new networks |
| `bt.sh` | test build with everything that exists now |
| `build20.py` | Submission builder: blend of finished runs -> calibration on cross-split copies -> hidden-donor evidence -> composition of the table -> scores. |
| `build21.py` | Submission builder, version 21: one blend per group of tables -> calibration on cross-split copies -> hidden-donor evidence -> EM shares of the … |
| `build22.py` | Submission builder, version 22.  One blend of the new networks per table -> calibration (temperature + biases on copies and held-out real rows of the … |
| `build27.sh` | submission from the new networks with the arithmetic features on top of the assembly K1 (sub_v25a) |
| `comp4.sh` | composition with the structure of the counts (compo4.py) for a build |
| `compavg.py` | Mean of several composition estimates (P(present), rows per generator, S). |
| `compo.py` | Which generators are in a table's test rows, and how many rows of each? Posteriors are calibrated on out-of-sample copies and held-out real rows … |
| `compo2.py` | Composition of the unlabelled test rows, second version: how common every generator is (over all tables) is learned from the test rows themselves … |
| `compo3.py` | Composition of the test rows of every table with three facts: (1) the number S of synthetic rows (train + test - 3N/4, N = exact table size read off … |
| `compo4.py` | Composition of the test rows of every table, as compo3.py, with the structure of the counts that the well separated tables show without any … |
| `donfin.py` | hidden-donor evidence at the very end: generators 1, 2 and 4 copy exact values of the hidden rows, so their rows share rare values with each other … |
| `final24b.sh` | file from retrained tables + the complete earlier assembly |
| `fmtcheck.py` | format and sanity check of a submission file against sample_submission.csv and the scored files |
| `grpfin.py` | Own weights of model groups in single tables for the attribution of an assembled run, in place: finished + sum lam_g (group - finished); the weights … |
| `hyb.py` | Hybrid run for the composition: real against synthetic from the detection run, the split among the generators from the attribution run (whose … |
| `isotest.sh` | proof that the package works without this working folder: code + stored model outputs + competition files in an empty folder, build, comparison with … |
| `labmix.py` | blends of single models on the labelled rows: attribution (and detection) AUC against the test rows weighted by the posterior of a finished run, and … |
| `labsub.py` | Labelled pairs of some tables in several assemblies (runs d24X / a24X made by asm24.sh or var24.sh): detection from d24X, attribution from a24X, … |
| `mix3.py` | Blend of finished runs with the composition of compo3.py: weights of the detection score = P(present), shares of the attribution score = expected … |
| `mk23.py` | Specs for post17.py from the final networks that exist. |
| `mkn1.sh` | plain-value mixture of the final file: old networks with the corrections for generators 1, 4, 6 (rawnn_k1c = fixnn.py) and the networks trained on … |
| `mkn3.py` | plain-value networks of the final file: mixture of training lengths and share per table chosen by out/nnopt.py |
| `mrg.py` | Complete run = run BASE with the tables TABLES taken from the partial assembly NEW (asm24.sh fills all other tables of a partial assembly with the … |
| `mrgq.sh` | mrg.py with the project environment |
| `post17.py` | post17 = post16 with "-" instead of the cv tags: no check run of the table, fixed slope SLO instead of the calibration; KEV = evaluation splits used. |
| `post27.py` | post27 = post17 with corrected copies of G1: env G1NEW=a9+g9 names the models trained with them; the odds of G1 against everything else come from … |
| `post28.py` | post28 = post27 + the same for generator 2 in the tables whose column split was wrong before (env G2NEW). |
| `prelink.sh` | the big in-between files of a build are written to the SSD from the start (links without a target yet) |
| `repro_v25a.sh` | check: the assembly of sub_v25a (newest model generation alone) from the stored model outputs gives the same file again |
| `smoke.sh` | the long way in small, about five minutes on a laptop: one simulated fit of table T14 (eight generators), every feature group, one scoring pass, … |
| `strictmain.py` | strict check of the networks with the group features (cv/{tag}_{t}.pkl, fits f620-f622, corrected copies only: G2-G8) next to the plain-value models … |
| `tidy27.sh` | on the laptop this script moved finished files to an external disk, here there is nothing to do |
| `tiltfin.py` | Last corrections of the generator likelihoods of an assembled run (attribution file a24.. and detection file d24.., in place) |
| `try.sh` | trial build with a settings file and changes in the environment |
| `var24.sh` | assembly variants for some tables |
