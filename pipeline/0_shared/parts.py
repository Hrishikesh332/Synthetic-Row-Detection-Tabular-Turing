"""Training specification of a table from the feature files that exist: python parts.py TABLE GROUPS [CANDIDATES]   -> spec string for fin.py (complete splits first)
fits made on Kaggle: folders t (k_tpu.py, with held-out likely-real test rows: HELDS=n,t) and u (k_full.py), splits f200-f499; KAG=0 leaves them out
CANDIDATES default: w:.. (T17, T36), q:f50-f61, k:all, n:all, m:f50-f53,f30,f31"""

import sys, os, glob


def parts(t, G, cand=None, opt=('cde', 'dg3')):
    ks = lambda sf: sorted(os.path.basename(f)[4:-4] for f in glob.glob(f'fx_{sf}/{t}_f*.npz'))
    E = lambda sf, k, g: g == 'base' or os.path.exists(f'{g}_{sf}/{t}_{k}_a.pkl')
    o = []
    C = cand or (['w', 'n'] if t in ('T17', 'T36') else ['q', 'k', 'n', 'm']) + (
        ['t', 'u'] if os.environ.get('KAG', '0') == '1' else []
    )
    for sf in C:
        for k in ks(sf):
            if not (
                200 <= int(k[1:]) < 500 or 1000 <= int(k[1:]) < 2000
                if sf in ('t', 'u')
                else 30 <= int(k[1:]) < 70
            ):
                continue
            if sf == 'm' and os.path.exists(f'fx_k/{t}_{k}.npz'):
                continue
            if os.environ.get('NEEDZ') == '1' and not (
                os.path.exists(f'fx_{sf}z/{t}_{k}.npz')
                and all(E(sf + 'z', k, g) for g in G if E(sf, k, g) and g not in ('cde',))
            ):
                continue
            miss = [g for g in G if not E(sf, k, g)]
            if any(g not in opt for g in miss):
                continue
            if (
                sf == 'q'
                and 'm' in C
                and os.path.exists(f'fx_m/{t}_{k}.npz')
                and len([g for g in G if not E('m', k, g)]) <= len(miss)
            ):
                continue
            o.append((len(miss), sf + ''.join('-' + g for g in miss), k))
    o.sort(key=lambda a: a[0])
    return o


if __name__ == '__main__':
    t, G = sys.argv[1], sys.argv[2].split(',')
    C = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    print(';'.join(f'{sf}:{k}' for _, sf, k in parts(t, G, C)))
