"""stage 5 of the reproduction package on a fresh Kaggle machine (processor session): code + stored model outputs from a data set, build, comparison with the file made on the laptop.
env NAME (file name to build), SETS (settings file), REF (name of the reference csv in the data set)"""

import os, glob, subprocess, tarfile, time, sys

t0 = time.time()
I = '/kaggle/input'
W = '/tmp/r'
os.makedirs(W + '/code', exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True, text=True, capture_output=True)
f = lambda n: sorted(glob.glob(f'{I}/**/{n}', recursive=True))[0]
root = os.path.dirname(f('sample_submission.csv'))
NAME, SETS, REF = os.environ['NAME'], os.environ['SETS'], os.environ['REF']
r = sh('which zsh || (apt-get update -qq && apt-get install -y -qq zsh)')
print('zsh', sh('which zsh').stdout.strip(), r.stderr[-300:], flush=True)
tarfile.open(f('code.bin')).extractall(W)
tarfile.open(f('inputs.bin')).extractall(W)
print(sorted(os.listdir(W)), f'{time.time()-t0:.0f}s', flush=True)
sh(f"sed -i 's#cp -Rn $2/ ./#cp -Rn $2/. ./#' {W}/code/setup.sh")
r = sh(
    f'cd {W}/code && chmod +x *.sh out/*.sh && ./setup.sh {root} {W}/inputs && {sys.executable} -c "import numpy,pandas,scipy,lightgbm,sklearn; print(numpy.__version__,pandas.__version__,scipy.__version__)" && ls | wc -l'
)
print(r.stdout[-600:], r.stderr[-1500:], flush=True)
c = open(f'{W}/code/common_i.py').read()
a = '    if not os.path.exists("/kaggle"): return Path(__file__).resolve().parent.parent\n'
if a in c:
    open(f'{W}/code/common_i.py', 'w').write(
        c.replace(
            a,
            '    p=Path(__file__).resolve().parent.parent\n    if (p/"sample_submission.csv").exists() or not os.path.exists("/kaggle"): return p\n',
        )
    )
    open(f'{W}/code/out/tidy27.sh', 'w').write('#!/bin/zsh\nexit 0\n')
p = os.path.dirname(sys.executable)
open(f'{W}/run.sh', 'w').write(
    f'#!/bin/zsh\nexport PATH={p}:$PATH\ncd {W}/code\n( . {SETS}; ./out/bt.sh {NAME} WRITE )\n'
)
r = sh(f'zsh {W}/run.sh')
print(r.stdout[-1500:], r.stderr[-1500:], f'{time.time()-t0:.0f}s', flush=True)
print(open(f'{W}/code/out/{NAME}.txt').read()[-5000:], flush=True)
import numpy as np, pandas as pd, shutil
from scipy.stats import spearmanr

a, b = pd.read_csv(f'{W}/submissions/{NAME}.csv'), pd.read_csv(f(REF))
assert (a.row_id == b.row_id).all()
shutil.copy2(f'{W}/submissions/{NAME}.csv', '/kaggle/working/submission.csv')
print(
    'identical bytes',
    open(f'{W}/submissions/{NAME}.csv', 'rb').read() == open(f(REF), 'rb').read(),
    '| largest difference',
    {c: float(np.abs(a[c] - b[c]).max()) for c in a.columns[1:]},
)
print(
    'rank correlation',
    {c: round(spearmanr(a[c], b[c])[0], 7) for c in a.columns[1:]},
    f'{time.time()-t0:.0f}s',
)
