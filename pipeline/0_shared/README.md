# Shared

Loaders, environment files and guards that every stage uses.

| File | Purpose |
|---|---|
| `common_i.py` | Shared loaders for the 2026-12-22 experiments (work_i). |
| `env.sh` |  |
| `envx.sh` |  |
| `exmap.py` | Exact affine map between two standardised versions of the same raw column: candidates from pairs of frequent values and of tail values, score = … |
| `loc_core.py` | blend and calibration helpers of loc.py without its command line |
| `packx.py` | Rows of the exact splits -> one file per table and split, {mechanism: rows}, shuffled, as the feature scripts read them (ROWSA). |
| `parts.py` | Training specification of a table from the feature files that exist |
| `permfix.py` | level columns of the group raw (rw_*_L#) are numbered by frequency; levels with equal frequency got a different order on another machine.  Finds … |
| `rare.py` | L_RARE was merged after generation (levels below 1 % of the rows), so a generator saw many small levels. Split it into pseudo-levels before fitting … |
| `safe2.sh` | on the laptop this script stopped a job when memory ran short, here it only runs the command |
| `setup.sh` | once, inside code/ |
| `sitecustomize.py` | only active with TRACEF=file: notes every file a python process opens (used once to list the inputs of the final assembly for the reproduction … |
