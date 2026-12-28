import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "pipeline"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FINAL = "sub_v27i"
SETTINGS = "out/setO.sh"
SHA256 = "de32006bb4742529872829ddf2ee4a11288aa2e89bf40f16346497517e0a2447"

TABLES = [f"T{i:02d}" for i in range(1, 39)]
GENERATORS = [f"G{i}" for i in range(1, 10)]
FAMILIES = {
    "G1": "Rank noise copy",
    "G2": "Row splice",
    "G3": "TVAE",
    "G4": "Sequential CART",
    "G5": "SMOTE",
    "G6": "TabDDPM",
    "G7": "Forest density",
    "G8": "CTGAN",
    "G9": "TabularARGN",
}
LABELS = {g: f"{g}  {FAMILIES[g]}" for g in GENERATORS}


def _first(candidates):
    for path in candidates:
        if path and Path(path).exists():
            return Path(path).resolve()
    return None


def _kaggle(name):
    return sorted(Path("/kaggle/input").rglob(name)) if Path("/kaggle/input").exists() else []


def data_folder():
    found = _first([os.environ.get("TT_DATA"), ROOT / "data"] + [p.parent for p in _kaggle("sample_submission.csv")])
    if found is None:
        raise FileNotFoundError("competition files not found, set TT_DATA or place them in data")
    return found


def inputs_source():
    return _first([os.environ.get("TT_INPUTS"), ROOT / "inputs", ROOT / "inputs.bin"] + _kaggle("inputs.bin"))


def work_folder():
    default = Path("/kaggle/working/work") if Path("/kaggle/working").exists() else ROOT / "work"
    return Path(os.environ.get("TT_WORK", default)).resolve()
