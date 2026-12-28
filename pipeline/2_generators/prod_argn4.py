"""G9 copies for the exact splits: TabularARGN (mostlyai-engine, Apache-2.0) with default settings, fitted on the exact-size fit set of a split (prod.fitset). Env PARTS="KS FULL;KS FULL", RS = fits per split, NR rows per fit, WK processes, BUDGET seconds, TT tables"""

import subprocess, sys, os, time, glob

if len(sys.argv) == 1 and not os.environ.get("CHILD"):
    if not os.path.exists("/tmp/ma/ok"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
    subprocess.run(
        "[ -f /tmp/ma/ok ] || (UV venv -q --python 3.12 /tmp/ma && UV pip install -q --python /tmp/ma/bin/python --index-strategy unsafe-best-match mostlyai-engine==2.8.2 'torch==2.14.0+cpu' 'torchvision==0.29.0+cpu' 'torchaudio==2.11.0+cpu' scipy pandas zstandard --extra-index-url https://download.pytorch.org/whl/cpu && touch /tmp/ma/ok)".replace(
            "UV ", sys.executable + " -m uv "
        ),
        shell=True,
        check=True,
    )
    env = dict(os.environ, CHILD="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TQDM_DISABLE="1", EXACT="1")
    T = os.environ["TT"].split(",") if os.environ.get("TT") else [f"T{i:02d}" for i in range(1, 39)]
    jobs = [
        f"{t},{k},{p.split()[1]},{r}"
        for r in os.environ.get("RS", "0").split(",")
        for p in os.environ["PARTS"].split(";")
        for k in p.split()[0].split(",")
        for t in T
    ]
    run = []
    t0 = time.time()
    B = float(os.environ.get("BUDGET", 36000))
    W = int(os.environ.get("WK", "4"))
    err = 0
    while jobs or run:
        err += sum(p.poll() not in (None, 0) for p in run)
        run = [p for p in run if p.poll() is None]
        while jobs and len(run) < W and time.time() - t0 < B:
            run.append(
                subprocess.Popen(["/tmp/ma/bin/python", os.path.abspath(__file__), jobs.pop(0)], env=env)
            )
        if time.time() - t0 > B:
            jobs = []
        time.sleep(0.3)
    print("G9 done", round(time.time() - t0), "s failed", err)
    sys.exit()
import warnings, logging, zlib

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
import numpy as np, pandas as pd, torch

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rare import split_rare, merge_rare
import prod
from common_i import load

t, k, full, r = sys.argv[1].split(",")
k = int(k)
r = int(r)
full = full == "1"
N = int(os.environ.get("NR", 600))
out = os.environ.get("ROWS", "/kaggle/working/rows_i")
f = f'{out}/G9_{t}_{"f" if full else ""}{k}_r{r}.parquet'
if os.path.exists(f):
    sys.exit()
tr, te, feats, num, cat = load(t)
A, R_, H, h = prod.fitset(t, k, full)
rs = np.random.RandomState(zlib.crc32(f"{t}|argnx|{k}|{full}|{r}".encode()) % 2**31)
from mostlyai.engine import TabularARGN

t0 = time.time()
B = split_rare(A[feats], cat, rs)
m = TabularARGN(random_state=int(rs.randint(1 << 30)), verbose=0)
m.fit(B)
S = m.sample(n_samples=int(N * 1.5))[feats].copy()
for c in num:
    S[c] = S[c].astype(float)
bad = np.zeros(len(S), bool)
for c in cat:
    bad |= (S[c].astype(str) == "_RARE_").values | S[c].isna().values
S = merge_rare(S[~bad], cat).iloc[:N].reset_index(drop=True)
for c in cat:
    S[c] = S[c].astype(str)
S.to_parquet(f + ".tmp", index=False)
os.replace(f + ".tmp", f)
print("G9", t, k, r, len(A), "rows fit", f"{time.time()-t0:.0f}s rejected {bad.mean():.3f}", flush=True)
