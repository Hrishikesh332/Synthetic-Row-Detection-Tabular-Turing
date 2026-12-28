"""Last corrections of the generator likelihoods of an assembled run (attribution file a24.. and detection file d24.., in place):
1. generator 4: my copies used one-hot trees, the data (labelled rows of T11, unlabelled test rows) say ordered codes: + log p(x | ordered codes, rare levels split) / p(x | one-hot) from out/g4llr (out/g4ev.py), share W4;
2. generators 3 and 8: the one real fit of the table differs from the average of my fits: + W38 * tilt (tilt.py: test rows weighted with their posterior against copies, five folds over the rows, mean of several fold splits).
python tiltfin.py d24NAME a24NAME     env W4 (1), W38 (.5), TDIR (s1+s2+s3+s4 = names in out/tilt), T4 (name in out/g4llr)"""

import os, sys
from common_i import *

W4, W38 = float(os.environ.get('W4', 1)), float(os.environ.get('W38', 0.5))
TD = [x for x in os.environ.get('TDIR', 's1+s2+s3+s4').split('+') if x]
T4 = os.environ.get('T4', 'f')
WP = float(os.environ.get('WP', 0))
TP_ = [x for x in os.environ.get('TDP', 'pp').split('+') if x]
TN_ = [x for x in os.environ.get('TDN', '').split('+') if x]
SG = {
    int(x.split(':')[0]): [float(y) for y in x.split(':')[1].split('+')]
    for x in os.environ.get('SG38', '').split(',')
    if x
}
WQ = float(os.environ.get('WQ', 0))
TQ = [x for x in os.environ.get('TDQ', 'q1+q2+q3+q4+q5').split('+') if x]
GQ = [int(x) for x in os.environ.get('GQ', '1,4,5,7,9').split(',')]
G4W = pd.read_pickle(os.environ['W4F']) if os.environ.get('W4F') else {}
W1 = float(os.environ.get('W1', 0))
T1 = os.environ.get('T1', 'g1n')
nm = lambda r, r0, l: l * r - np.log(np.mean(np.exp((l * r0).clip(-20, 20))))
W6 = float(os.environ.get('W6', 0))
G6A = pd.read_pickle(os.environ.get('W6F', 'out/g6a_share.pkl')) if W6 else {}
TP = set(os.environ.get('TPARTS', '1+4+6+38+q').split('+'))


def corr(t, ix, TP=TP):
    """(rows of ix) x 10: what is added to the log likelihoods of real, G1..G9"""
    C = np.zeros((len(ix), 10))
    src = ix.get_level_values(0).values.astype(str)
    rid = ix.get_level_values(1).values
    ok = 0
    f = f'out/g4llr/{T4}_{t}.pkl'
    if '4' in TP and W4 and os.path.exists(f):
        z = pd.read_pickle(f)
        j = [z['names'].index(v) for v in ('code20', 'code20 rare')]
        w4 = G4W.get(t)
        lr = (
            (lambda A: np.log(w4[0] + np.exp(A[:, j]) @ w4[1:]))
            if w4 is not None
            else (lambda A: A[:, j].mean(1))
        )
        m = dict(zip(z['test'], lr(z['A'])))
        l = dict(zip(z['lab'], lr(z['AL']))) if len(z['lab']) else {}
        C[:, 4] += W4 * np.array([m.get(r, 0.0) if s == 'test' else l.get(r, 0.0) for s, r in zip(src, rid)])
        ok += 1
    f = f'out/g4llr/{T1}_{t}.pkl'
    if '1' in TP and W1 and os.path.exists(f):
        z = pd.read_pickle(f)
        m = dict(zip(z['test'], z['A'][:, 1]))
        l = dict(zip(z['lab'], z['AL'][:, 1])) if len(z['lab']) else {}
        C[:, 1] += W1 * np.array([m.get(r, 0.0) if s == 'test' else l.get(r, 0.0) for s, r in zip(src, rid)])
        ok += 1
    f = f'out/g4llr/v6_{t}.pkl'
    if '6' in TP and W6 and t in G6A and os.path.exists(f):
        z = pd.read_pickle(f)
        a = G6A[t]
        lr = lambda q: np.log(2 * (a * (1 - q) + (1 - a) * q))
        m = dict(zip(z['test'], lr(z['pB'])))
        l = dict(zip(z['lab'], lr(z['pBL']))) if len(z['lab']) else {}
        C[:, 6] += W6 * np.array([m.get(r, 0.0) if s == 'test' else l.get(r, 0.0) for s, r in zip(src, rid)])
        ok += 1
    fs = [g for g in (f'out/tilt/{d}_{t}.pkl' for d in TD) if os.path.exists(g)]
    if '38' in TP and W38 and fs:
        for g in (3, 8):
            v = []
            for h in fs:
                z = pd.read_pickle(h)
                if g not in z['o']:
                    continue
                o = z['o'][g]
                m = dict(zip([tuple(k) for k in z['key']], o['r']))
                v.append((np.array([m.get((s, r), 0.0) for s, r in zip(src, rid)]), o['r0']))
            if v:
                r = np.mean([a for a, _ in v], 0)
                r0 = np.mean([np.sort(b) for _, b in v], 0)
                C[:, g] += nm(r, r0, SG[g][0] if g in SG else W38)
                ok += 1
    if '38' in TP and WP:
        for h in TP_:
            f = f'out/tilt/{h}_{t}.pkl'
            if not os.path.exists(f):
                continue
            z = pd.read_pickle(f)
            for g in (3, 8):
                if g not in z['o']:
                    continue
                o = z['o'][g]
                m = dict(zip([tuple(k) for k in z['key']], o['r']))
                C[:, g] += nm(
                    np.array([m.get((s, r), 0.0) for s, r in zip(src, rid)]),
                    o['r0'],
                    (SG[g][1] if g in SG else WP) / len(TP_),
                )
                ok += 1
    if '38' in TP and TN_:
        for h in TN_:
            f = f'out/tilt/{h}_{t}.pkl'
            if not os.path.exists(f):
                continue
            z = pd.read_pickle(f)
            for g in (3, 8):
                if g not in z['o'] or len(SG.get(g, [])) < 3:
                    continue
                o = z['o'][g]
                m = dict(zip([tuple(k) for k in z['key']], o['r']))
                C[:, g] += nm(
                    np.array([m.get((s, r), 0.0) for s, r in zip(src, rid)]), o['r0'], SG[g][2] / len(TN_)
                )
                ok += 1
    fs = [g for g in (f'out/tilt/{d}_{t}.pkl' for d in TQ) if os.path.exists(g)]
    if 'q' in TP and WQ and fs:
        for g in GQ:
            v = []
            for h in fs:
                z = pd.read_pickle(h)
                if g not in z['o']:
                    continue
                o = z['o'][g]
                m = dict(zip([tuple(k) for k in z['key']], o['r']))
                v.append((np.array([m.get((s, r), 0.0) for s, r in zip(src, rid)]), o['r0']))
            if v:
                r = np.mean([a for a, _ in v], 0)
                r0 = np.mean([np.sort(b) for _, b in v], 0)
                C[:, g] += nm(r, r0, WQ)
                ok += 1
    return C, ok


if __name__ == '__main__':
    n = 0
    for N in sys.argv[1:]:
        f = f'out/build21_{N}.pkl'
        A = dict(pd.read_pickle(f))
        for t in list(A):
            ix, L = A[t][0], np.asarray(A[t][1], float).copy()
            C, ok = corr(t, ix)
            A[t] = (ix, L + C, *A[t][2:])
            n += ok
        os.path.islink(f) and os.unlink(f)
        pd.to_pickle(A, f)
    print(
        'corrections of generators',
        os.environ.get('TPARTS', '1+4+6+38+q'),
        n,
        'table parts in',
        len(sys.argv) - 1,
        'files',
    )
