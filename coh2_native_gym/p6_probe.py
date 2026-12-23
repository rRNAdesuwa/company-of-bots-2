"""Compare the compiled production equations against Team v2, CPU only."""
import ctypes as C
import os
import time

import numpy as np

from p6_convert import BUILD, HOSTS, seed, need

VECTOR = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')


class Forward:
    def __init__(self, policy, reference=False):
        self.dims = (52, 48, 16, 64, 44) if reference else (116, 64, 32, 112, 80)
        dll = 'p6_reference.dll' if reference else 'p6_infer.dll'
        self.lib = C.CDLL(str(BUILD/'Release'/dll))
        self.lib.policy_open.restype = C.c_void_p
        self.lib.policy_open.argtypes = [C.c_char_p, C.c_char_p]
        self.lib.policy_close.argtypes = [C.c_void_p]
        self.lib.policy_close.restype = None
        self.lib.policy_step.argtypes = [C.c_void_p, C.c_float, VECTOR, VECTOR, VECTOR,
                                         C.c_int, VECTOR, VECTOR, VECTOR]
        self.handle = self.lib.policy_open(os.fsencode(policy.model), os.fsencode(policy.opt))
        need(self.handle, 'C model/critic load')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.policy_close(self.handle)
        self.handle = None

    def step(self, dt, x, y, pts, mh, sh):
        need(self.handle and (x.size, y.size, pts.shape[1], mh.size, sh.size) == self.dims
             and pts.ndim == 2 and len(pts) <= 20 and mh.flags.writeable and sh.flags.writeable, 'step layout')
        out = np.empty(48+len(pts), np.float32)
        need(self.lib.policy_step(self.handle, dt, x, y, pts, len(pts), mh, sh, out), 'step failed')
        return out


def parity(host, size, steps=128):
    rng = np.random.default_rng(2406)
    def random(*shape):
        return rng.standard_normal(shape, dtype=np.float32)
    def pad(v, n):
        return np.pad(v, [(0, 0)]*(v.ndim-1)+[(0, n-v.shape[-1])])
    errors = dict.fromkeys(('macro', 'micro', 'gate', 'value', 'point', 'recurrent'), 0.)
    mh, sh = random(64), random(44)
    a, b = pad(mh, 112), pad(sh, 80)
    with Forward(seed(host, 1), True) as old, Forward(seed(host, size)) as new:
        for j in range(steps):
            x, y, pts = random(52), random(48), random(20, 16)
            dt = (.05, 1.5, 4, 6, 9)[j%5]
            left = old.step(dt, x, y, pts, mh, sh)
            right = new.step(dt, pad(x, 116), pad(y, 64), pad(pts, 32), a, b)
            diff = np.abs(left-right)
            for name, values in zip(errors, (diff[:30], diff[30:46], diff[19:22], diff[46:48],
                                              diff[48:], np.abs(np.r_[mh-a[:64], sh-b[:44]])), strict=True):
                need(np.isfinite(values).all() and values.max() < 1e-5, f'{name} at step {j}')
                errors[name] = max(errors[name], float(values.max()))
    return errors


def benchmark(steps=2000):
    rng = np.random.default_rng(6)
    x, y, pts, a, b = [rng.standard_normal(s, dtype=np.float32) for s in (116, 64, (20, 32), 112, 80)]
    with Forward(seed('soviet', 4)) as policy:
        times = []
        for i in range(steps+100):
            start = time.perf_counter_ns()
            policy.step(1.5, x, y, pts, a, b)
            if i >= 100:
                times.append((time.perf_counter_ns()-start)/1e6)
    return dict(n=steps, mean_ms=float(np.mean(times)), p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)), p99_ms=float(np.percentile(times, 99)))


if __name__ == '__main__':
    for host in HOSTS:
        for size in (2, 3, 4):
            print(host, size, parity(host, size))
    print(benchmark())
