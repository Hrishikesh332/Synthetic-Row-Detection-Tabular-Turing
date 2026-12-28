import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import FINAL, PIPELINE, SETTINGS, SHA256


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _shell(command, folder):
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    return subprocess.run(
        ["zsh", "-c", command],
        cwd=folder,
        env={**os.environ, "PATH": path, "MPLBACKEND": "Agg"},
        text=True,
        capture_output=True,
    )


def _unpack(source, work):
    if source.is_dir():
        return source
    target = work / "inputs"
    if not target.exists():
        with tarfile.open(source) as archive:
            archive.extractall(work)
    return target


def lay_out(code):
    with open(PIPELINE / "layout.csv") as handle:
        for row in csv.DictReader(handle):
            target = code / row["runs_as"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PIPELINE / row["file"], target)
            if target.suffix == ".sh":
                target.chmod(0o755)


def prepare(work, data, inputs):
    work.mkdir(parents=True, exist_ok=True)
    code = work / "code"
    if not code.exists():
        lay_out(code)
    for name in ("train", "test", "sample_submission.csv"):
        link = work / name
        if not link.exists():
            link.symlink_to(data / name)
    done = _shell(f"./setup.sh '{work}' '{_unpack(inputs, work)}'", code)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return code


def assemble(work, data, inputs, name=FINAL, settings=SETTINGS):
    start = time.time()
    code = prepare(work, data, inputs)
    target = work / "submissions" / f"{name}.csv"
    if target.exists():
        target.unlink()
    done = _shell(f"( . {settings}; ./out/bt.sh {name} WRITE )", code)
    if not target.exists():
        log = code / "out" / f"{name}.txt"
        raise RuntimeError((log.read_text()[-3000:] if log.exists() else "") + done.stderr[-2000:])
    return target, time.time() - start


def compare(rebuilt, reference):
    new, old = pd.read_csv(rebuilt), pd.read_csv(reference)
    columns = list(old.columns[1:])
    return {
        "rows": len(new),
        "same row order": bool((new["row_id"] == old["row_id"]).all()),
        "identical bytes": sha256(rebuilt) == sha256(reference),
        "matches submitted file": sha256(rebuilt) == SHA256,
        "largest difference": float(np.abs(new[columns].to_numpy() - old[columns].to_numpy()).max()),
        "lowest rank correlation": float(min(spearmanr(new[c], old[c])[0] for c in columns)),
    }


def long_way_in_small(work, data, inputs):
    code = prepare(work, data, inputs)
    done = _shell("./out/smoke.sh", code)
    steps = [line.split(" | ")[0].split() for line in done.stdout.splitlines() if " code " in line]
    return pd.DataFrame(
        [{"step": s[0], "exit code": int(s[2]), "seconds": int(s[3].rstrip("s"))} for s in steps]
    )
