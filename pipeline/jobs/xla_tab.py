"""Test in the background of k_tpu.py: does the table model run on the accelerator chips, how fast, and does it give the same numbers as on the processor?"""

import os, sys, time, subprocess, traceback

os.environ['PJRT_DEVICE'] = 'TPU'
T0 = time.time()
os.environ.update(
    TPU_VISIBLE_DEVICES='0',
    TPU_VISIBLE_CHIPS='0',
    TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1',
    TPU_PROCESS_BOUNDS='1,1,1',
)


def say(*a):
    print(f'[xla {time.time()-T0:.0f}s]', *a, flush=True)


subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'tabicl==2.2.1'])
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', 'einops', 'psutil', 'huggingface_hub', 'transformers'],
    capture_output=True,
)
import numpy as np, torch

torch.set_num_threads(8)
from tabicl import TabICLRegressor, TabICLClassifier

rs = np.random.RandomState(0)
X = rs.randn(2400, 12).astype('float32')
y = X[:, 0] * X[:, 1] + rs.randn(2400) * 0.3
Q = rs.randn(4000, 12).astype('float32')
c = np.digitize(X[:, 2] + X[:, 3] * 0.5 + rs.randn(2400) * 0.5, [-1, 0, 1])
ref = {}
for nm, C, yy in (('regressor', TabICLRegressor, y), ('classifier', TabICLClassifier, c)):
    m = C(n_estimators=1, device='cpu', random_state=0, norm_methods=['none'])
    m.fit(X, yy)
    t = time.time()
    f = (
        (lambda m: m.predict(Q, output_type='raw_quantiles'))
        if nm == 'regressor'
        else (lambda m: m.predict_proba(Q))
    )
    ref[nm] = np.asarray(f(m))
    say(nm, 'processor', ref[nm].shape, '%.1fs' % (time.time() - t))
    try:
        import torch_xla, torch_xla.core.xla_model as xm

        dev = xm.xla_device()
        say('device', dev, xm.xla_real_devices([str(dev)]) if hasattr(xm, 'xla_real_devices') else '')
        for way in ('direct', 'patched'):
            try:
                if way == 'direct':
                    m = C(n_estimators=1, device=dev, random_state=0, norm_methods=['none'], use_amp=False)
                    m.fit(X, yy)
                else:
                    m = C(n_estimators=1, device='cpu', random_state=0, norm_methods=['none'], use_amp=False)
                    m.fit(X, yy)
                    m.device_ = dev
                    m.model_.to(dev)
                for i in range(4):
                    t = time.time()
                    o = np.asarray(f(m))
                    say(
                        nm,
                        way,
                        'pass',
                        i,
                        '%.2fs' % (time.time() - t),
                        'largest difference to the processor %.4f' % np.abs(o - ref[nm]).max(),
                        'mean %.5f' % np.abs(o - ref[nm]).mean(),
                    )
                break
            except Exception as e:
                say(nm, way, 'failed', repr(e)[:600])
                say(traceback.format_exc()[-1500:])
    except Exception as e:
        say('no accelerator', repr(e)[:500])
        say(traceback.format_exc()[-1200:])
say('test finished')
