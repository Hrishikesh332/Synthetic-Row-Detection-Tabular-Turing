"""Specs for post17.py from the final networks that exist.   python mk23.py det|att [TABLES]   -> one spec per line:  TABLE|-|@tag=w,..[|detector=w]
det: both learning-rate cycles (easy tables: the first one half), passes with every real row as reference (a0, b0) and passes of the training splits (ap, bp); att: second cycle only.
trees: f3t, f3x (random thresholds) (masked softmax, 800 rounds, passes 0 and p) get the share T3 (att T3A .5; det T3D .35, hard tables .25 with the models after 350 rounds, T17,T36 .1, T23,T06 .15: labelled rows) of the table's weight, where they exist; otherwise f2t0 with the share TW
PWDT = the same for the detection (1), DAH / DAE = weight of the first learning-rate cycle in the detection on hard / easier tables (1, .5)
env PWAT, PWDTT = the same for the trees (default PWA, PWDT); env PWA = weight of the passes of the training splits in the attribution (1.5; labelled rows prefer 1..2), OLDW = weight of networks that a newer training replaced (f2 where h2 exists, g1 where k2 exists: .3 and 0)
env WC = weight of the plausibility networks relative to the others per table (all:2,T38:1), TW = share of the trees (.3), DWT = weight of the in-context detector per table (T30:.5,T14:.5: there it helps in the check runs; it hurts on T22's labelled rows), SKIP = tags left out"""

import sys, os

mode = sys.argv[1]
T = sys.argv[2].split(',') if len(sys.argv) > 2 else [f'T{i:02d}' for i in range(1, 39)]
E = lambda a, t: os.path.exists(f'cv/{a}_{t}.pkl') and os.path.getsize(f'cv/{a}_{t}.pkl') > 1000
HARD = 'T27,T17,T36,T23,T06,T30,T13,T22,T33,T14,T03,T37,T16,T29'.split(',')
WC = dict(x.split(':') for x in os.environ.get('WC', 'all:2,T38:1,T15:1,T12:1').split(',') if x)
QD = os.environ.get('QD', '1') == '1'
DF = dict(
    T3D='all:.5,' + ','.join(f'{x}:.25' for x in HARD) + ',T17:.1,T36:.1,T23:.15,T06:.15',
    T3A='all:.55,T38:.75,' + ','.join(f'{x}:.5' for x in HARD),
)
T3D, T3A = [dict(x.split(':') for x in os.environ.get(k, DF[k]).split(',') if x) for k in ('T3D', 'T3A')]
TW, DWT = float(os.environ.get('TW', 0.3)), dict(
    x.split(':') for x in os.environ.get('DWT', 'T30:.5,T14:.5').split(',') if x
)
SK = os.environ.get('SKIP', '').split(',')
PWA = float(os.environ.get('PWA', 1.5))
PWDT, DAH, DAE = [float(os.environ.get(k, d)) for k, d in (('PWDT', 1.0), ('DAH', 1.0), ('DAE', 0.5))]
PWAT, PWDTT = [float(os.environ.get(k) or d) for k, d in (('PWAT', PWA), ('PWDTT', PWDT))]
OF, OG = [float(x) for x in os.environ.get('OLDW', '.3,0').split(',')]
NEW = dict(x.split(':') for x in os.environ.get('NEWT', '').split(',') if x)
WN = dict(x.split(':') for x in os.environ.get('WNEW', '').split(',') if x)
NONEW = os.environ.get('NOOLDT') == '1'
import json

WO = json.load(open(os.environ['WOPT'])) if os.environ.get('WOPT') else {}
NODET = [x for x in os.environ.get('NODET', '').split('+') if x]
ONLYA, NOATT = [os.environ.get(k, '').split('+') for k in ('ONLYA', 'NOATT')]
WN0, WNT = WN, {
    x.split(':')[0]: dict(y.split('=') for y in x.split(':')[1].split(';'))
    for x in os.environ.get('WNT', '').split(',')
    if x
}
for t in T:
    WN = {**WN0, **WNT.get(t, {})}
    o = []
    tot = 0
    used = set()
    for X in ('c2', 'g1', 'h2', 'k2', 'f2'):
        Ys = [y for y in NEW.get(X, '').split('+') if y and E(f'{y}Ab0', t)]
        if X in SK or not (E(f'{X}Ab0', t) or Ys):
            continue
        Ns = [y for y in (Ys or [X]) if y not in used]
        if not Ns:
            continue
        used.update(Ns)
        w = float(WC.get(t, WC.get('all', 1))) if X in ('c2', 'g1', 'k2') else 1.0
        if X == 'f2' and 'h2' not in SK and E('h2Ab0', t):
            w *= OF
        if X == 'g1' and 'k2' not in SK and E('k2Ab0', t):
            w *= OG
        if w <= 0:
            continue
        for s in ('a', 'b') if mode == 'det' else ('b',):
            v = w * (1.0 if mode == 'att' or s == 'b' else DAH if t in HARD else DAE)
            if t in WO and mode == 'det':
                v = w * 2 * float(WO[t][s])
            if v <= 0:
                continue
            for N in Ns:
                for p in ('0', 'p'):
                    if p == 'p' and X == 'g1':
                        continue
                    if mode == 'det' and s == 'b' and N in ONLYA:
                        continue
                    if (mode == 'att' and N in NOATT) or (mode == 'det' and N in NODET):
                        continue
                    u = v * float(WN.get(N, 1)) * ((PWA if mode == 'att' else PWDT) if p == 'p' else 1.0)
                    if u > 0 and E(f'{N}A{s}{p}', t):
                        o.append(f'@{N}A{s}{p}={u:g}')
                        tot += u
    if not o:
        continue
    ts = float((T3D if mode == 'det' else T3A).get(t, (T3D if mode == 'det' else T3A)['all']))
    if t in WO:
        ts = float(WO[t]['ts'] if mode == 'det' else WO[t]['att'])
    FT = [y for y in NEW.get('f3t', '').split('+') if y and E(y + '0', t)] or (
        [] if NONEW and used - {'c2', 'g1', 'h2', 'k2', 'f2'} else ['f3t'] if E('f3t0', t) else []
    )
    if ts > 0 and FT:
        q = 'q350' if mode == 'det' and t in HARD and QD else ''
        q = WO[t]['q'] if t in WO and mode == 'det' else q
        X3 = [
            x for x in FT + ['f3x'] if x not in SK and E(f'{x}{q}0', t) and not (mode == 'det' and x in NODET)
        ]
        r = PWDTT if mode == 'det' else PWAT
        L3 = [
            (f'{x}{q}{p}', (1.0 if p == '0' else r) * float(WN.get(x, 1)))
            for x in X3
            for p in ('0', 'p')
            if (p == '0' or r > 0) and E(f'{x}{q}{p}', t)
        ]
        n = sum(w for _, w in L3)
        for g, w in L3:
            o.append(f'@{g}={tot*ts/(1-ts)*w/n:.3g}')
    elif TW > 0 and not NONEW and E('f2t0', t):
        o.append(f'@f2t0={tot*TW/(1-TW):.3g}')
    dw = float(DWT.get(t, DWT.get('all', 0)))
    d = (
        f'|ic1A0={dw:g}'
        if mode == 'det'
        and dw > 0
        and os.path.exists(f'sv/ic1A0_{t}.pkl')
        and os.path.getsize(f'sv/ic1A0_{t}.pkl') > 1000
        else ''
    )
    print(f'{t}|-|' + ','.join(o) + d)
