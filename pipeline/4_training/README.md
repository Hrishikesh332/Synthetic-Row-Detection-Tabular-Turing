# Training

Networks and boosted trees per table, plain value networks, pair models and detection trees.

| File | Purpose |
|---|---|
| `dtree.py` | Detection trees: real against the mixture of the present generators (every present generator the same weight), real examples = released rows and … |
| `dtree2.py` | Detection trees with a larger pool of donors.  The splits f200-f219 and f260-f299 (and f220-f259 of the tables that got them after midnight, see … |
| `dtree3.py` | Detection trees with a larger pool of donors.  The splits f200-f219 and f260-f299 (and f220-f259 of the tables that got them after midnight, see … |
| `fin.py` | Final networks per table: one run, two learning-rate cycles. After cycle 1 (few steps) and after cycle 2 the evaluation and scoring rows are … |
| `fin3.py` | (made by mkfin3.py) Final networks per table: one run, two learning-rate cycles. After cycle 1 (few steps) and after cycle 2 the evaluation and … |
| `fit.py` | LightGBM posterior per table on cached features, pooled over splits. |
| `g14f.py` | First against fourth generator on the plain values (trees with rank differences of dependent columns, both generators simulated in any number): … |
| `g14n.py` | first against fourth generator on the plain values with a very large number of simulated rows (both generators are cheap): strict hold-out by real … |
| `g14x.py` | last stage of g14f.py with a larger population: released real rows and test rows that are very likely real are the base rows of the simulated fits. |
| `icb.py` | TabICLv2 as a detector (real against synthetic) on the features of nx.py; output in the form of cv/TAG_t.pkl so that loc.py can blend it (the … |
| `icf.py` | TabICL detector (real against the mixture of the generators) on the splits of fin.py: context = nr distinct released real rows and ns synthetic rows … |
| `icg.py` | TabICLv2 on the features of nx.py, one problem per question instead of one problem for everything |
| `lablen.py` | AUC of single plain-value networks on the labelled rows by training length (thousandths against the first folder), means per generator and for the … |
| `lcho.sh` | learning curve on the strict hold-out: masked trees trained on 5, 10, 20 clean fits, and bigger trees on 20; judged on f519,f620,f621,f622 |
| `lgm.py` | LightGBM partners with a masked softmax (generators absent from a fit do not compete there); several settings on one loading of the rows. |
| `mkg2.py` | trees (i9) and network (q9) with the corrected copies of generator 2 (folders *_tb): commands |
| `mlpf.py` | Neural network ensemble on the engineered features, one per table (same rows, classes and weights as fit.py). |
| `n24cpu.sh` | long training of the plain-value networks on the processor (second and third lane next to the graphics chip) |
| `nnmix.py` | mean of several plain-value networks per table (log probabilities, weights renormalised over the folders that have the table) |
| `nnopt.py` | mixture of the plain-value networks with different training lengths per table: every mixture of up to three folders in quarters gets the label-free … |
| `nnpick.py` | share of the longer trained plain-value network (24,000 steps) in the mixture of the plain-value networks, per table, with the label-free score … |
| `nx.py` | Per-table network ensemble on many splits, feature groups may be missing in some of them (missing = 0 plus an indicator). |
| `pairlen.py` | own training length of the plain-value network inside the pair of generators 1 and 4: the finished mixture stays, only the network behind the pair … |
| `pairopt.py` | weights of the three models behind the pair of generators 1 and 4 (main networks : trees of the pair : plain-value network) per table: every weight … |
| `pool.py` | Pooled in-table posterior: one LightGBM per table, trained on the copies and reference rows of all splits together, scores averaged over the splits. |
| `q_icf.sh` | TabICL detector for the final networks. |
| `raw9.py` | Which generator made a row?  Trees on the plain values and on rank differences of dependent columns, trained on every simulated fit; first and fourth … |
| `rawadd.py` | more rows of the cheap generators for tables with few simulated fits: every 1000 rows come from their own fit on a random fit set of the hidden size. |
| `rawdetp.py` | Production: the plain-value network with a tenth class "real" (strict check: rawdet.py, out/detblend.py).  Inputs: ranks among all released rows and … |
| `rawfix.py` | Arrays of the plain-value network with an honest reference.  A copy contains exact values of the rows it was fitted on; counted among ALL released … |
| `rawg14.py` | New rows of the generators 1 and 4 in the arrays of the plain-value networks (28 Dec, out/g4ev.py): generator 1 with rank noise of sd .032-.04 … |
| `rawgn.py` | more starting rows for generators 1 and 4: the joint structure of a pseudo-real table comes from rows of a simulated generator (TabDDPM copies), its … |
| `rawkp.py` | more fits of the slow generators for tables with few fits: the older fits f30-f49 and f62 (folder rows_kp, same recipe: out/kpsim.py, classifier old … |
| `rawnb.py` | plain values of all simulated fits as arrays for rawnn.py (own process: LightGBM and torch never together). |
| `rawnn.py` | Which generator made a row?  Network on the plain values: every number through learned periodic features, categories through embeddings, eight … |
| `rawplus.py` | more rows of the cheap generators with a larger pool of donors: released real rows and test rows with p(real) > .9 (no labels, only the posterior of … |
| `rawrel.py` | rows of the cheap generators whose hidden fit set is drawn from ALL rows of the population that are almost surely real: released rows, test rows with … |
| `retrain_check.sh` | check: retrain one network from scratch on the laptop (command from manifest/trainings.json, new tag so nothing is overwritten) and compare its … |
| `retrain_cmp.py` | Compare a retrained network with the stored one on the scoring rows (test rows + labelled rows) of a table. |
| `rx.py` | Networks trained and evaluated on splits from several feature folders, for example references of different size. |
| `shr.py` | share of the plain-value network per table, with the exact formula of addraw.py: (1-s)*main + s*plain, pair 1-4 with the special trees; label-free … |
