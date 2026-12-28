#!/bin/zsh
# once, inside code/:   ./setup.sh DATA [INPUTS]      DATA = folder with train/, test/ and sample_submission.csv, INPUTS = folder with the stored model outputs (same layout as code/)
mkdir -p big/out_big big/tmp cv out/subtmp ../submissions
for x in train test sample_submission.csv; do [ -e ../$x ] || ln -s $1/$x ../$x; done
[ -n "$2" ] && cp -Rn $2/. ./
echo ready
