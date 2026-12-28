import os

if os.environ.get('TRACEF'):
    import sys

    _f = open(os.environ['TRACEF'], 'a', buffering=1)
    _s = set()

    def _h(ev, a):
        if ev != 'open' or not isinstance(a[0], (str, bytes)):
            return
        p = os.fsdecode(a[0])
        m = str(a[1])
        k = (p, m)
        if (
            k in _s
            or p.startswith(('/opt/', '/dev/', '/usr/', '/System', '/private/var', '/Library'))
            or p.endswith(('.pyc', '.py'))
        ):
            return
        _s.add(k)
        _f.write(f'{m}\t{p}\n')

    sys.addaudithook(_h)
