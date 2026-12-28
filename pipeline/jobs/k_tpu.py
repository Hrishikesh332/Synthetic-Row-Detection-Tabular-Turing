"""Kaggle job for a machine with very many processor cores: new fits of all nine generators for whole groups of exact splits, then every processor feature with the clean reference (same steps as q_fq4.sh with SFX=n SEMH=.4), in a pipeline:
the features of one group are computed while the copies of the next group are made.   env KS (f300-f399), TAB, BUDGET seconds, GROUP splits per round, NNEW rows per source, MAXGB, KIN/KOUT/KTMP (local tests), WK, G9=0 (without TabularARGN)
Output: o/{table}.tar with fx_t/.., coc_t/.., rel_t/.., raw_t/.., hp_t/.., sib_t/.., dgn_t/.., dg1_t/.., dg3_t/.., rows_tp/.. (numbers cut to 12 bits of mantissa), o/log.txt"""

import os, sys, glob, shutil, subprocess, time, tarfile, threading

t0 = time.time()
I = os.environ.get('KIN', '/kaggle/input')
W = os.environ.get('KOUT', '/kaggle/working')
TMP = os.environ.get('KTMP', '/tmp')
LOCAL = bool(os.environ.get('KIN'))
LK = threading.Lock()
O = W + '/o'
os.makedirs(O, exist_ok=True)


def say(*a):
    s = ' '.join(str(x) for x in a)
    with LK:
        print(f'[{time.time()-t0:6.0f}s]', s, flush=True)
        open(O + '/log.txt', 'a').write(f'[{time.time()-t0:6.0f}s] {s}\n')


find = lambda n: sorted(glob.glob(f'{I}/**/{n}', recursive=True))[0]
src = os.path.dirname(os.path.dirname(find('work_i/feat.py')))
P = TMP + '/p'
shutil.copytree(src, P, dirs_exist_ok=True)
os.chdir(P + '/work_i')
os.makedirs('out', exist_ok=True)
for f in glob.glob(W + '/src/*'):
    b = os.path.basename(f)
    if b != 'k_tpu.py' and os.path.isfile(f):
        shutil.copy(f, 'out' if b in ('ntab.pkl', 'grid2.pkl', 'preal_w2.pkl', 'vrows.pkl') else '.')
shutil.copy('out/ntab.pkl', 'ntab.pkl') if os.path.exists('out/ntab.pkl') else None
comp = os.path.dirname(find('sample_submission.csv'))
[
    os.symlink(f'{comp}/{x}', f'{P}/{x}')
    for x in ('train', 'test', 'sample_submission.csv')
    if LOCAL and not os.path.lexists(f'{P}/{x}')
]
NC = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 4
NC = int(os.environ.get('WK') or NC)
A = 'T09,T20,T38,T24,T22,T08,T17,T10,T31,T04,T37,T28,T34,T35,T01,T12,T26,T19,T33,T15,T32,T29,T11,T05,T03,T13,T30,T07,T06,T16,T25,T02,T23,T27,T18,T14,T21,T36'.split(
    ','
)
T = os.environ.get('TAB', 'all')
A = A if T == 'all' else [t for t in A if t in T.split(',')]
HARD = 'T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29'.split(',')
R = 'T36,T23,T06,T13,T03,T16,T31,T26,T21,T12,T33,T22,T24,T17,T09'.split(',')
F = 'T05,T11,T38,T15,T32,T35,T10,T37,T02,T18,T19,T28,T20'.split(',')
try:
    mem = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') // 2**30
except Exception:
    mem = 0
say(
    'cores',
    NC,
    'memory GB',
    mem,
    'tables',
    len(A),
    'free disk GB',
    shutil.disk_usage(TMP).free // 2**30,
    shutil.disk_usage(W).free // 2**30,
)
PYX = sys.executable
IMP = 'import numpy,pandas,sklearn,scipy,torch,numba,joblib,lightgbm,zstandard,pyarrow; print(*[m.__version__ for m in (numpy,pandas,sklearn,scipy,torch,numba,joblib,lightgbm,pyarrow)])'


def works(p):
    r = subprocess.run([p, '-c', IMP], capture_output=True, text=True)
    say(p, 'versions', (r.stdout + r.stderr[-300:]).strip())
    return r.returncode == 0


if not LOCAL:
    for i in range(3):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], capture_output=True)
        u = [sys.executable, '-m', 'uv']
        subprocess.run(u + ['venv', '-q', '--clear', '--python', '3.12', '/tmp/ve'], capture_output=True)
        r = subprocess.run(
            u
            + [
                'pip',
                'install',
                '-q',
                '--python',
                '/tmp/ve/bin/python',
                '--index-strategy',
                'unsafe-best-match',
                'numpy==1.26.4',
                'pandas==2.3.3',
                'scikit-learn==1.8.0',
                'scipy==1.17.1',
                'numba==0.64.0',
                'joblib==1.4.2',
                'lightgbm==4.6.0',
                'zstandard==0.25.0',
                'pyarrow==23.0.1',
                'torch==2.9.1+cpu',
                'uv',
                '--extra-index-url',
                'https://download.pytorch.org/whl/cpu',
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and works('/tmp/ve/bin/python'):
            PYX = '/tmp/ve/bin/python'
            break
        say('own environment failed', i, (r.stdout + r.stderr)[-500:])
        time.sleep(20)
    else:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', 'lightgbm', 'zstandard', 'skrub', 'pyarrow'],
            check=False,
        )
        works(PYX)
one = {
    a: '1'
    for a in 'OMP_NUM_THREADS VECLIB_MAXIMUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS NUMBA_NUM_THREADS BLIS_NUM_THREADS'.split()
}
RD, PK = TMP + '/r', P + '/work_i/rows_tp'
[os.makedirs(d, exist_ok=True) for d in (RD, PK, 'rel_t')]
for f in glob.glob('rel_c/S_*.pkl'):
    shutil.copy(f, 'rel_t')
ec = dict(
    os.environ,
    TT_DATA=comp,
    PYTHONPATH=f'{P}/src:.:{P}/work_g:{P}/work',
    EXACT='1',
    OUTD=RD,
    ROWS=RD,
    NUMBA_CACHE_DIR=TMP + '/nb',
    LOKY_MAX_CPU_COUNT='400',
    **one,
)
[ec.pop(a, None) for a in ('XV', 'VREF', 'SEM', 'WITHA', 'SEMH')]
ec['SEMP'] = 'out/preal_w2.pkl'
NN = os.environ.get('NNEW', '400')
N1 = str(int(NN) + 20)
ef = dict(
    ec,
    FULL='1',
    SEMP='out/preal_w2.pkl',
    SEMH='.4',
    SEM='1',
    WITHA='1',
    MISSOK='2',
    SMALL='1',
    FX='fx_t',
    COC='coc_t',
    REL='rel_t',
    DGN='dgn_t',
    HP='hp_t',
    SIB='sib_t',
    DG1='dg1_t',
    DG3='dg3_t',
    ROWSA=PK,
    B4='24',
    B7='6',
    NNEW=NN,
    NOLD='0',
    OLD='o_G3_tvr,o_G4_n20,o_G7_arf,o_G8_bw3',
)
ev = dict(ef, VREF='1', XV='1')
M = os.environ.get('MECH') or 'G6c=G6c,G6a=G6a,G8=G8L,G3=G3L,G7d=G7d,G7=G7,G2=G2,G1a=G1a,G1b=G1b,G4=G4e,G5=G5'


def run(a, env, name, quiet=False):
    t = time.time()
    r = subprocess.run([PYX, '-W', 'ignore', *[str(x) for x in a]], env=env, capture_output=True, text=True)
    o = r.stdout + r.stderr
    bad = [l[:200] for l in o.split('\n') if 'Error' in l or 'Traceback' in l or 'FAIL' in l]
    (quiet and not r.returncode and not bad) or say(
        name,
        'code',
        r.returncode,
        '%.0fs' % (time.time() - t),
        bad[:3],
        o.strip()[-160:].replace('\n', ' | ') if r.returncode or name in ('copies', 'G9', 'pack') else '',
    )
    return o


SH = r'''
import sys,os,glob,pickle,numpy as np,zstandard,tarfile; from joblib import Parallel, delayed
def cut(a):
    if isinstance(a,np.ndarray) and a.dtype==np.float32: b=a.copy().view(np.uint32); m=np.isfinite(a); b[m]=(b[m]+0x800)&0xFFFFF000; c=b.view(np.float32); c[~np.isfinite(c)&m]=a[~np.isfinite(c)&m]; return c
    return a
def one(f):
    try:
        if f.endswith('.npz'):
            z=dict(np.load(f,allow_pickle=True)); np.savez_compressed(f+'.tmp.npz',**{k:cut(v) for k,v in z.items()}); os.replace(f+'.tmp.npz',f); return 0
        b=open(f,'rb').read(); x=pickle.loads(zstandard.ZstdDecompressor().decompress(b) if b[:4]==b'\x28\xb5\x2f\xfd' else b)
        if isinstance(x,dict):
            for k,v in x.items():
                if hasattr(v,'dtypes') and len(v) and (v.dtypes==np.float32).all(): x[k]=type(v)(cut(np.ascontiguousarray(v.values)),index=v.index,columns=v.columns)
        c=zstandard.ZstdCompressor(6).compress(pickle.dumps(x,protocol=4)); open(f+'.tmp','wb').write(c); os.replace(f+'.tmp',f); return 0
    except Exception as e: print('Error shave',f,repr(e)[:200]); return 1
def pack(t,ks,out):
    n=0
    with tarfile.open(f'{out}/{t}.tar','a') as z:
        for k in ks:
            for d in ('fx_t','coc_t','rel_t','raw_t','hp_t','sib_t','dgn_t','dg1_t','dg3_t'):
                for f in glob.glob(f'{d}/{t}_{k}_a.pkl')+glob.glob(f'{d}/{t}_{k}.npz')+glob.glob(f'{d}/{t}_{k}.pkl'): z.add(f); os.remove(f); n+=1
            if os.path.exists(f'rows_tp/{t}_{k}.pkl'): z.add(f'rows_tp/{t}_{k}.pkl'); os.remove(f'rows_tp/{t}_{k}.pkl'); n+=1
    return n
T,ks,W,out=sys.argv[1].split(','),sys.argv[2].split(','),int(sys.argv[3]),sys.argv[4]; fs=[f for t in T for k in ks for d in ('fx_t','coc_t','rel_t','raw_t','hp_t','sib_t','dgn_t','dg1_t','dg3_t') for f in glob.glob(f'{d}/{t}_{k}_a.pkl')+glob.glob(f'{d}/{t}_{k}.npz')]
e=Parallel(W)(delayed(one)(f) for f in fs); n=Parallel(min(W,len(T)))(delayed(pack)(t,ks,out) for t in T); print('files',len(fs),'failed',sum(e),'packed',dict(zip(T,n)) if len(set(n))>4 else sorted(set(n)))
'''
open('shave.py', 'w').write(SH)
wk = lambda q: max(int(round(NC * q)), 1)


def copies(g):
    k = ','.join(x.lstrip('f') for x in g)
    al = ','.join(A)
    en = dict(ec, N=N1, N6=N1, NFIT='', MILD='0')
    t = time.time()
    th = []
    if os.environ.get('G9', '1') == '1':
        th.append(
            threading.Thread(
                target=run,
                args=(
                    ['prod_argn4.py'],
                    dict(ec, PARTS=f'{k} 1', RS='0', NR=N1, TT=al, WK=str(wk(0.3)), BUDGET='9000'),
                    'G9',
                ),
            )
        )
    th.append(threading.Thread(target=run, args=(['mkex.py', f'{k} 1', wk(0.85), M, al], en, 'copies')))
    [x.start() for x in th]
    [x.join() for x in th]
    run(['packx.py', RD, PK, f'{k} 1', al, wk(0.4)], dict(ec, ADD='0', MILD='0'), 'pack')
    [os.remove(f) for x in g for f in glob.glob(f'{RD}/*_{x}.parquet') + glob.glob(f'{RD}/*_{x}_r*.parquet')]
    return time.time() - t


def features(g, box):
    k = ','.join(x.lstrip('f') for x in g)
    t = time.time()
    X = [x for x in A if x in ('T17', 'T36')]
    Y = [x for x in A if x not in X]
    th = []

    def lane(jobs):
        for a, e, n in jobs:
            run(a, e, n)

    pk = lambda S, L: ','.join(x for x in S if x in L)
    for S, e, s, nm in ((Y, ef, 1.0, ''), (X, ev, 0.12, ' T17 T36')):
        if not S:
            continue
        al = ','.join(S)
        w = lambda q: max(wk(0.75 * q * s), 1)
        L = [
            [(['feat.py', k, w(0.34), al], e, 'feat' + nm)],
            [
                (['cooc.py', k, w(0.2), al], e, 'cooc' + nm),
                (['rel2.py', k, w(0.2), al], e, 'rel2' + nm),
                (['rawf.py', 'raw_t', k, w(0.2), al], e, 'rawf' + nm),
                (['heapf.py', k, w(0.2), al], e, 'heapf' + nm),
            ],
            [(['dgen.py', k, w(0.3), al], e, 'dgen' + nm)],
            [(['dgen1.py', k, w(0.15), al], e, 'dgen1' + nm)],
        ]
        if pk(S, R):
            L.append([(['sibr.py', k, w(0.1), pk(S, R)], e, 'sibr' + nm)])
        if pk(S, F):
            L.append([(['sibf.py', k, w(0.1), pk(S, F)], e, 'sibf' + nm)])
        if pk(S, HARD):
            L.append([(['dgen3.py', k, w(0.2), pk(S, HARD)], e, 'dgen3' + nm)])
        th += [threading.Thread(target=lane, args=(l,)) for l in L]
    [x.start() for x in th]
    [x.join() for x in th]
    o = run(['shave.py', ','.join(A), ','.join(g), wk(0.5), O], ec, 'shave')
    box['t'] = time.time() - t
    gb = sum(os.path.getsize(f) for f in glob.glob(O + '/*')) / 1e9
    box['gb'] = gb
    say('GROUP', g[0], 'to', g[-1], 'features %.0fs' % box['t'], 'output %.2f GB' % gb, o.strip()[-260:])


if os.environ.get('XLA') == '1' and os.path.exists('xla_tab.py'):
    xl = subprocess.Popen(
        [sys.executable, 'xla_tab.py'],
        stdout=open(O + '/xla.txt', 'w'),
        stderr=subprocess.STDOUT,
        env=dict(os.environ, TT_DATA=comp),
    )
KS = sum(
    [
        (
            [f'f{i}' for i in range(int(k.split('-')[0].lstrip('f')), int(k.split('-')[1].lstrip('f')) + 1)]
            if '-' in k
            else [k]
        )
        for k in os.environ['KS'].split(',')
    ],
    [],
)
B = float(os.environ.get('BUDGET', '30000'))
G = int(os.environ.get('GROUP') or max(NC // 18, 1))
MX = float(os.environ.get('MAXGB', '18.5'))
tc = tf = 0.0
prev = None
box = {}
done = 0
last = G
while KS:
    g = KS[:G]
    q = len(g) / last
    if done:
        left = B - (time.time() - t0)
        need = lambda q: 1.12 * (tc + tf) * (0.25 + 0.75 * q)
        while q > 0.2 and need(q) > left:
            q *= 0.6
        if q <= 0.2:
            say('no time left for', KS[0], 'and later')
            break
        g = KS[: max(int(last * q), 1)]
        if (
            box.get('gb')
            and box['gb'] / max(done - (last if prev and prev.is_alive() else 0), 1) * (done + len(g)) > MX
        ):
            say('output limit reached')
            break
    KS = KS[len(g) :]
    c = copies(g)
    tc = max(tc * 0.5, c / (0.25 + 0.75 * len(g) / last))
    say('GROUP', g[0], 'to', g[-1], 'copies %.0fs' % c)
    if prev:
        prev.join()
        tf = max(tf * 0.5, box.get('t', 0))
    box = {}
    prev = threading.Thread(target=features, args=(g, box))
    prev.start()
    done += len(g)
    if tf == 0:
        prev.join()
        tf = box.get('t', 0)
if prev:
    prev.join()
try:
    xl.poll() is None and xl.kill()
    say('xla test:', open(O + '/xla.txt').read()[-3000:])
except NameError:
    pass
say(
    'finished: splits',
    done,
    'files',
    len(glob.glob(O + '/*.tar')),
    '%.2f GB' % (sum(os.path.getsize(f) for f in glob.glob(O + '/*')) / 1e9),
)
