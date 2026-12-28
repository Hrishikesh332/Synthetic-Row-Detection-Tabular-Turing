"""Push one local script (plus helper modules) as a private Kaggle script kernel.
python kpush.py SLUG main.py [--files a.py b.py] [--gpu | --tpu] [--datasets owner/name ..] [--kernels owner/slug ..] [--env K=V ..]"""

import argparse, base64, json, os, subprocess, zlib
from pathlib import Path

SCR = Path("./store/kpush")
K = str(Path(__file__).resolve().parent.parent / ".venv-kaggle/bin/kaggle")
USER = "KAGGLE_USER"
p = argparse.ArgumentParser()
p.add_argument("slug")
p.add_argument("main")
p.add_argument("--files", nargs="*", default=[])
p.add_argument("--gpu", action="store_true")
p.add_argument("--tpu", action="store_true")
p.add_argument("--datasets", nargs="*", default=[])
p.add_argument("--kernels", nargs="*", default=[])
p.add_argument("--env", nargs="*", default=[])
p.add_argument("--dry", action="store_true")
p.add_argument("--raw", action="store_true", help="push the main file as it is (R scripts)")
a = p.parse_args()
d = SCR / a.slug
d.mkdir(parents=True, exist_ok=True)
blob = {
    Path(f).name: base64.b64encode(zlib.compress(Path(f).read_bytes(), 9)).decode()
    for f in a.files + [a.main]
}
code = f'''import base64, os, runpy, sys, zlib
SRC = "/kaggle/working/src"; os.makedirs(SRC, exist_ok=True)
FILES = {json.dumps(blob)}
for n, b in FILES.items(): open(os.path.join(SRC, n), "wb").write(zlib.decompress(base64.b64decode(b)))
os.environ.update({json.dumps(dict(e.split("=", 1) for e in a.env))})
os.environ["PYTHONPATH"] = SRC + ":" + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, SRC); os.chdir("/kaggle/working")
sys.argv = ["{Path(a.main).name}"]
runpy.run_path(os.path.join(SRC, "{Path(a.main).name}"), run_name="__main__")
'''
code = Path(a.main).read_text() if a.raw else code
fn = "code.R" if a.main.endswith(".R") else "code.py"
(d / fn).write_text(code)
meta = dict(
    id=f"{USER}/{a.slug}",
    title=a.slug.replace("-", " "),
    code_file=fn,
    language="r" if fn.endswith(".R") else "python",
    kernel_type="script",
    is_private=True,
    enable_gpu=a.gpu,
    enable_tpu=a.tpu,
    enable_internet=True,
    dataset_sources=a.datasets,
    competition_sources=["dal-tabular-turing"],
    kernel_sources=a.kernels,
)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print(len(code) // 1024, "KB", meta["id"])
if not a.dry:
    cmd = [K, "kernels", "push", "-p", str(d)] + (
        ["--accelerator", "NvidiaTeslaT4"] if a.gpu else ["--accelerator", "TpuV5E8"] if a.tpu else []
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-600:])
