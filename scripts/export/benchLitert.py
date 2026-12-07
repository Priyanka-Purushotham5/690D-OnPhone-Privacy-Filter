import argparse
import json
import os
import platform
import statistics
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="artifacts")
ap.add_argument("--tag", default="stub")
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
modelDir = args.dir

def RssMb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        with open('/proc/self/status') as f:
            for l in f:
                if l.startswith('VmRSS'):
                    return int(l.split()[1]) / 1024

def Load(name, threads=args.threads):
    it = Interpreter(model_path=f'{modelDir}/{name}', num_threads=threads)
    r = it.get_signature_runner()
    names = sorted(r.get_input_details(), key=lambda n: int(n.rsplit('_', 1)[-1]))
    return r, names

rng = np.random.default_rng(0)
ids = rng.integers(1000, 29000, (16, 64)).astype(np.int32)
am = np.ones((16, 64), np.int32); am[:, 40:] = 0
tt = np.zeros((16, 64), np.int32); tt[:, 20:40] = 1
out = {}
for prec in ('fp32', 'int8', 'int4'):
    base = RssMb()
    r, n = Load(f'item_encoder_{args.tag}_{prec}.tflite')
    r(**dict(zip(n, [ids, am, tt])))
    ts = []
    for _ in range(20):
        t = time.perf_counter(); r(**dict(zip(n, [ids, am, tt]))); ts.append((time.perf_counter() - t) * 1000)
    out[f'item_encoder_{prec}'] = {'median_ms_per_16_items': round(statistics.median(ts), 1),
                                   'rss_increase_mb': round(RssMb() - base, 1),
                                   'file_mb': round(os.path.getsize(f'{modelDir}/item_encoder_{args.tag}_{prec}.tflite') / 1e6, 1)}
    del r
for prec in ('fp32', 'int8'):
    r, n = Load(f'screen_layer_{args.tag}_{prec}.tflite')
    vecs = rng.standard_normal((1, 130, 384)).astype(np.float32)
    lay = rng.random((1, 130, 5)).astype(np.float32)
    ty = np.full((1, 130), 3, np.int32); ty[0, 0] = 0; ty[0, 1] = 1; ty[0, 2:25] = 2
    mk = (ty != 3).astype(np.int32)
    r(**dict(zip(n, [vecs, lay, ty, mk])))
    ts = []
    for _ in range(50):
        t = time.perf_counter(); r(**dict(zip(n, [vecs, lay, ty, mk]))); ts.append((time.perf_counter() - t) * 1000)
    out[f'screen_layer_{prec}'] = {'median_ms': round(statistics.median(ts), 2)}
out['machine'] = {'cpu': platform.processor() or platform.machine(), 'system': platform.system(),
                  'threads': args.threads}
print(json.dumps(out, indent=1))
