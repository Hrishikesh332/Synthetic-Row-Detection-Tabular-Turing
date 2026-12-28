#!/bin/zsh
# proof that the package works without this working folder: code + stored model outputs + competition files in an empty folder, build, comparison with the file made here
#   ./out/isotest.sh FOLDER SETTINGS NAME REFERENCE.csv      FOLDER/code (mkrepro.py), FOLDER/inputs (out/inlist.py)
cd $1/code || exit 1
export PATH=/opt/anaconda3/bin:$PATH
./setup.sh .. $1/inputs
( . $2; ./out/bt.sh $3 WRITE )
tail -5 out/$3.txt | cut -c1-200; ls -la ../submissions; cmp ../submissions/$3.csv $4 && echo "IDENTICAL byte for byte: $3 $4"
