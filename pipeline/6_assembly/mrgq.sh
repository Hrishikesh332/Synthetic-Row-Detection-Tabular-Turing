#!/bin/zsh
# mrg.py with the project environment
cd .; . ./envx.sh; $PY -W ignore mrg.py "$@"
