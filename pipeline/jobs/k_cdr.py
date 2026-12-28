"""Kaggle job (graphics cards): plausibility of every cell given the other cells of its row (TabICLv2), second version.
Differences to cde_q.py: number columns on the normal-score scale of the reference (columns whose values sit in a narrow pile were invisible before), and every available real row is context (up to CMAX) instead of 1000.
Input: cdeq_r/{table}_f10xx.npz (training fits: copies, fit rows, held-out test rows are scored) and cdeq_xr/{table}_f80..83.npz (test and labelled rows are scored; a likely-real test row is never in its own context).
Output: cdr/{r|x}/F_{table}_{fit}.npz (F half precision, NaN = not scored; names; src), log.txt.   Import: python cde_x.py import DIR cde_xx
env KV=1 (context encoded once), CMAX, NN copies per source, NA fit rows, MODES rank|rank,raw, KF folds of the scoring passes, BUDGET seconds, TAB tables (order = priority), FIT fits, PASS scoring passes"""

import os, sys, glob, subprocess, time, json

t0 = time.time()
LOCAL = bool(os.environ.get('KIN'))
I = os.environ.get('KIN', '/kaggle/input')
O = os.environ.get('KOUT', '/kaggle/working')
CMAX = int(os.environ.get('CMAX', 4000))
BUD = float(os.environ.get('BUDGET', 30000))
ORDER = 'T17,T27,T36,T23,T22,T30,T06,T14,T33,T34,T13,T38,T03,T07,T37,T32,T16,T15,T08,T19,T31,T01,T26,T12,T18,T10,T04,T21,T28,T25,T29,T35,T05,T11,T02'.split(
    ','
)


def say(*a):
    s = f'[{time.time()-t0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    open(O + '/log.txt', 'a').write(s + '\n')


if os.environ.get('CHILD') is None:
    if not LOCAL:
        r = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', 'tabicl==2.2.1'], capture_output=True, text=True
        )
        say('pip', r.returncode, r.stderr[-200:])
    os.makedirs(O + '/cdr/r', exist_ok=True)
    os.makedirs(O + '/cdr/x', exist_ok=True)
    os.makedirs(
        os.environ.setdefault('LOCKD', ('/tmp' if not LOCAL else O) + f'/lock_{os.getpid()}'), exist_ok=True
    )
    import torch

    n = max(torch.cuda.device_count(), 1)
    T = [t for t in (os.environ.get('TAB') or ','.join(ORDER)).split(',')]
    FT = (os.environ.get('FIT') or ','.join(f'f{k}' for k in range(1000, 1026))).split(',')
    PS = (os.environ.get('PASS') or 'f80,f81,f82,f83').split(',')
    if not LOCAL:
        for z in glob.glob(I + '/**/*.tar', recursive=True):
            subprocess.run(['tar', '-xf', z, '-C', '/tmp'])
            say('unpacked', z)
    F = {
        ('x' if 'cdeq_xr' in f else 'r', *os.path.basename(f)[:-4].split('_')): f
        for f in sorted(
            {
                f
                for r_ in (I, '/tmp')
                if not LOCAL or r_ == I
                for f in glob.glob(r_ + '/**/T*.npz', recursive=True)
                if 'cdeq_xr' in f or 'cdeq_r' in f
            },
            key=lambda f: ('cdeq_rs' in f or 'cdeq_xrs' in f, f),
        )
    }
    J = []
    for a, b in ((PS[:2], FT[:4]), (PS[2:], FT[4:8]), ([], FT[8:13]), ([], FT[13:])):
        for t in T:
            J += [('x', t, k) for k in a if ('x', t, k) in F] + [('r', t, k) for k in b if ('r', t, k) in F]
    say('cards', n, torch.__version__, 'files', len(F), 'jobs', len(J))
    json.dump([[*j, F[j]] for j in J], open(O + '/jobs.json', 'w'))
    P = [
        subprocess.Popen(
            [sys.executable, '-W', 'ignore', __file__],
            env=dict(os.environ, CHILD=str(i), CUDA_VISIBLE_DEVICES=str(i)),
        )
        for i in range(n)
    ]
    [p.wait() for p in P]
    say('finished, files', len(glob.glob(O + '/cdr/*/F_*.npz')), 'of', len(J))
    sys.exit(0)
import numpy as np, torch, warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, O + '/src')
from cde import est, num_feats
from scipy.stats import norm

NN, NA, KF, MODES = (
    int(os.environ.get('NN', 600)),
    int(os.environ.get('NA', 1200)),
    int(os.environ.get('KF', 4)),
    os.environ.get('MODES', 'rank').split(','),
)
LOCK = os.environ['LOCKD']


def ns(ref, v):
    u, c = np.unique(ref, return_counts=True)
    m = (np.cumsum(c) - c / 2) / len(ref)
    return norm.ppf(np.interp(v, u, m).clip(0.3 / len(ref), 1 - 0.3 / len(ref))).astype(np.float32)


def cells(XR, XQ, cols, isn, sem, sc, full, seed, XS=None):
    """XR reference, XQ rows of the file, sem = likely-real test rows that may be context, sc = rows to be scored"""
    n, m, d = len(XR), len(XQ), len(cols)
    rs = np.random.RandomState(seed)
    w = rs.permutation(np.where(sem)[0])
    ir = rs.permutation(n)[:CMAX]
    K = KF if full and len(w) and n < CMAX else 1
    w = w[: int(max(CMAX - len(ir), 0) / ((1 - 1 / K) if K > 1 else 1))]
    fq = rs.randint(0, K, m)
    fq[w] = np.arange(len(w)) % K
    qs = np.where(sc)[0]
    mq = 1200 if len(ir) + len(w) < 2600 else 600
    N_ = []
    V = []
    XS = (
        XR[:0]
        if XS is None
        else XS[
            rs.permutation(len(XS))[: max(CMAX - len(ir) - int(len(w) * ((1 - 1 / K) if K > 1 else 1)), 0)]
        ]
    )
    mq = mq if len(ir) + len(w) + len(XS) < 2600 else 600
    REF = np.vstack([XR, XQ[w], XS])
    num = [bool(isn[j]) and len(np.unique(REF[:, j])) > 10 for j in range(d)]
    for md in MODES:
        A, B, C = XR.copy(), XQ.copy(), XS.copy()
        if md == 'rank':
            for j in range(d):
                if num[j]:
                    A[:, j] = ns(REF[:, j], XR[:, j])
                    B[:, j] = ns(REF[:, j], XQ[:, j])
                    C[:, j] = ns(REF[:, j], XS[:, j]) if len(XS) else C[:, j]
        for j, c in enumerate(cols):
            y = A[:, j]
            yq = B[:, j]
            ys = C[:, j]
            use = [i for i in range(d) if i != j]
            s = 1.0
            if num[j]:
                s = np.subtract(*np.quantile(y, [0.84, 0.16])) / 2
                s = s if s > 0 else y.std() + 1e-9
            else:
                lev = np.unique(np.r_[y, yq[w], ys])
                y = np.searchsorted(lev, y)
                ys = np.searchsorted(lev, ys)
                yq = np.where(np.isin(yq, lev), np.searchsorted(lev, yq).clip(0, len(lev) - 1), -1)
            res = np.full((m, 3 if num[j] else 2), np.nan, np.float32)
            for f in range(K):
                iq = qs[fq[qs] == f] if K > 1 else qs
                if not len(iq):
                    continue
                ex = w[fq[w] != f] if K > 1 else w[~sc[w]]
                CX = np.vstack([A[ir], B[ex], C])[:, use]
                CY = np.r_[y[ir], yq[ex], ys]
                if len(np.unique(CY)) < 2:
                    res[iq] = 0
                    continue
                e = est('r' if num[j] else 'c', f)
                e.kv_cache = e.kv_cache if num[j] or len(np.unique(CY)) <= 10 else False
                e.fit(CX, CY)
                a = 0
                q = mq
                while a < len(iq):
                    b = iq[a : a + q]
                    z, v = B[b][:, use], yq[b]
                    try:
                        P_ = e.predict(z, output_type='raw_quantiles') if num[j] else e.predict_proba(z)
                    except RuntimeError as x:
                        if 'memory' not in str(x).lower() or q < 40:
                            raise
                        q //= 2
                        torch.cuda.empty_cache() if torch.cuda.is_available() else torch.mps.empty_cache()
                        continue
                    if num[j]:
                        res[b] = np.column_stack(num_feats(P_, v, s))
                    else:
                        p = np.zeros((len(z), len(lev)))
                        p[:, e.classes_.astype(int)] = P_
                        v = v.astype(int)
                        po = np.where(v >= 0, p[np.arange(len(z)), v.clip(0)], 0)
                        res[b] = np.column_stack([np.log(po + 1e-4), (p * (p <= po[:, None] + 1e-9)).sum(1)])
                    a += len(b)
            tag = 'all' if md == 'rank' else 'raw'
            nm = ('pit', 'l0', 'l1') if num[j] else ('lp', 'pv')
            N_ += [f'{c}__{tag}_{x}' for x in nm]
            V.append(res)
    V = np.concatenate(V, 1)
    E = []
    EN = []
    for md in MODES:
        tag = 'all' if md == 'rank' else 'raw'
        g = lambda e: V[:, [i for i, x in enumerate(N_) if any(x.endswith(f'__{tag}_{q}') for q in e)]]
        l, l0, p = g(('l1', 'lp')), g(('l0', 'lp')), g(('pit',))
        pre = 'cde_all' if md == 'rank' else 'cde_raw'
        E += [l.sum(1), l.min(1), l0.sum(1)]
        EN += [pre + '_sum', pre + '_min', pre + '_sum0']
        if p.shape[1]:
            t = (1 - 2 * np.abs(p - 0.5)).clip(1e-3, 1)
            E += [-np.log(t).mean(1), ((p - 0.5) ** 2).mean(1)]
            EN += [pre + '_fish', pre + '_z2']
    return (
        np.column_stack([V] + E).astype(np.float16),
        N_ + EN,
        len(ir) + int(len(w) * ((1 - 1 / K) if K > 1 else 1)) + len(XS),
        K,
    )


done = 0
for kind, t, k, f in json.load(open(O + '/jobs.json')):
    g = f'{O}/cdr/{kind}/F_{t}_{k}.npz'
    if time.time() - t0 > BUD:
        say('card', os.environ['CHILD'], 'time limit')
        break
    if os.path.exists(g):
        continue
    try:
        os.close(os.open(f'{LOCK}/{kind}_{t}_{k}', os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        continue
    t1 = time.time()
    try:
        z = np.load(f)
        XR, XQ = z['XR'], z['XQ']
        src = z['src'].astype(str)
        cols = [str(x) for x in z['cols']]
        sem = np.zeros(len(src), bool)
        sem[: len(z['sem'])] = z['sem']
        s0 = 1000 + int(z['k'])
        r = np.random.RandomState(s0)
        sc = np.zeros(len(src), bool)
        full = kind == 'x'
        if full:
            sc |= np.isin(src, ['test', 'L'])
        else:
            for a in np.unique(src):
                if a in ('test', 'L', 'R') or a == 'H' and os.environ.get('SCH') != '1':
                    continue
                w = np.where(src == a)[0]
                sc[r.permutation(w)[:NA] if a == 'A' else w[:NN]] = True
            if 'held' in z.files and os.environ.get('NOHELD') != '1':
                h = z['held']
                sc[: len(h)] |= h
        F, names, nc, K = cells(
            XR, XQ, cols, z['isnum'], sem, sc, full, s0, z['XS'] if 'XS' in z.files else None
        )
        F[~sc] = np.nan
        np.savez_compressed(g + '.tmp.npz', F=F, names=np.array(names), src=src)
        os.replace(g + '.tmp.npz', g)
        done += 1
        say(
            'card',
            os.environ['CHILD'],
            kind,
            t,
            k,
            'scored',
            int(sc.sum()),
            'columns',
            len(cols),
            'context',
            nc,
            'folds',
            K,
            f'{time.time()-t1:.0f}s',
        )
    except Exception as e:
        say('FAIL', kind, t, k, repr(e)[:300])
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
say('card', os.environ['CHILD'], 'done', done)
