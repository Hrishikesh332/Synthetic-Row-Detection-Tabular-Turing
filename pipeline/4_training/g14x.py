"""last stage of g14f.py with a larger population: released real rows and test rows that are very likely real are the base rows of the simulated fits.   python g14x.py TABLES WORKERS THREADS   -> out/g14x/{t}.pkl      env CUT (.93) smallest P(real), M rows per generator and model, SEEDS models"""

from g14f import *
import re

if __name__ == '__main__':
    GO, XO, LP = E_('G14O', 'out/g14'), E_('G14XO', 'out/g14x'), E_('G14L', 'g14f')
    os.makedirs(XO, exist_ok=True)
    W, TH = int(sys.argv[2]), int(sys.argv[3])
    CUT = E_('CUT', 0.93)
    txt = ''.join(
        open(f'out/{f}').read() for f in sorted(os.listdir('out')) if re.match(LP + r'_\d+\.txt', f)
    )
    for t in sys.argv[1].split(','):
        if os.path.exists(f'{XO}/{t}.pkl') or not os.path.exists(f'{GO}/{t}.pkl'):
            continue
        t0 = time.time()
        O = pd.read_pickle(f'{GO}/{t}.pkl')
        m = re.findall(rf'^{t} numbers .*rounds \[([^\]]*)\]', txt, re.M)
        NF = int(1.15 * np.mean([int(x) for x in m[-1].split(',')])) if m else 700
        tr, te, D, feats, num, cat, X_, isn, h = setup(t)
        P = pd.read_pickle(os.environ['SEMP'])[t]
        B = pd.concat([D[feats], te[feats][P > CUT]], ignore_index=True)
        nn, S = pairs(D, feats, isn, num, cat)
        lr = tr[tr.label != 'real']
        T = codes(pd.concat([te[feats], lr[feats]]), feats, isn, num, cat, D)
        z = 0
        for e in range(E_('SEEDS', 3)):
            a, b = many(t, M, B, num, cat, feats, h, isn, D, W, 700000 + 5000 * e, m=1000)
            z = z + fit(a, b, nn, S, TH, 200 + e, NF).predict(ext(T, nn, S, K), raw_score=True) / E_(
                'SEEDS', 3
            )
        q = np.corrcoef(z, O['raw'])[0, 1]
        pd.to_pickle(dict(O, z=z * O['slope'], raw=z), f'{XO}/{t}.pkl')
        print(
            t,
            'base rows',
            len(D),
            '+',
            len(B) - len(D),
            'rounds',
            NF,
            'correlation with the first version %.3f' % q,
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
