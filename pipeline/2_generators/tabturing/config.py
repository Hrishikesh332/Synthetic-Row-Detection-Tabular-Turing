"""Locations, table names and generator names used by every stage, and the run controls set by the environment.

    TT_DATA      competition files (train/, test/, sample_submission.csv); default data/
    TT_OUT       outputs; default outputs/
    TT_JOBS      parallel workers (default 8)
    TT_TABLES    comma-separated subset of tables (code checks only; the submission needs all 38)
    TT_SMOKE     1: tiny models and copies, to check the code path only (the scores are meaningless)
    TT_DEVICE    torch device of the TVAE and diffusion copies (default cpu, which reproduces the submitted file)
    TT_DEADLINE  unix time after which no new job starts; a stage that stops early exits with DEADLINE_EXIT and
                 resumes from its finished jobs when it is run again
"""

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TT_DATA", REPO / "data"))
OUT = Path(os.environ.get("TT_OUT", REPO / "outputs"))

FEATURES = OUT / "features"
ZOO = OUT / "zoo"
REFERENCE = OUT / "reference"
ROWS = OUT / "copies" / "rows"
POSTERIOR = OUT / "copies" / "posterior"
G2_SPLITS = OUT / "copies" / "g2"
SUBMISSIONS = OUT / "submissions"

ALL_TABLES = [f"T{i:02d}" for i in range(1, 39)]
TABLES = os.environ["TT_TABLES"].split(",") if os.environ.get("TT_TABLES") else ALL_TABLES
GENS = [f"G{i}" for i in range(1, 10)]
N_JOBS = int(os.environ.get("TT_JOBS", 8))
SMOKE = os.environ.get("TT_SMOKE") == "1"
DEVICE = os.environ.get("TT_DEVICE", "cpu")
DEADLINE = float(os.environ.get("TT_DEADLINE", "inf"))
DEADLINE_EXIT = 3


def out_of_time():
    return time.time() > DEADLINE


def finish(done):
    """End a stage: exit with DEADLINE_EXIT if the deadline left some of its jobs undone."""
    if not done:
        print("deadline reached: stage incomplete, run it again to resume", flush=True)
        sys.exit(DEADLINE_EXIT)


def by_size(tables):
    """Largest tables first, so that parallel stages finish sooner. Does not change any result."""
    size = (
        lambda t: (DATA / "train" / f"{t}.csv").stat().st_size + (DATA / "test" / f"{t}.csv").stat().st_size
    )
    return sorted(tables, key=lambda t: -size(t))


def atomic_pickle(obj, path):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pd.to_pickle(obj, tmp)
    tmp.replace(path)
