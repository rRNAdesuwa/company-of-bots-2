"""Packed MJA4 exporter, C11/C++17 FFI and asynchronous parity checks."""
import ctypes as ct
import os
import shutil
import struct
import subprocess
import sys
from itertools import chain
from time import perf_counter_ns

import cpu4
import numpy as np
import torch

from data import select
from duplex import read_duplex
from events import Session
from export import flat
from fit_duplex import WORK, DEST
from native_stream import extra, inputs, PTR, C_DIR
from replay import ROOT, PUB, groups, consecutive, dataset, sha, write


def export_duplex(net, path):
    if (not (path.resolve().is_relative_to(DEST.resolve()) or path.resolve().is_relative_to(WORK.resolve()))
            or path.suffix != ".mja"):
        raise ValueError("权重必须保存在第三阶段目录内")
    base = flat(net.base.packed())
    # The MJA3 core layout remains byte-compatible. Append only new tensors.
    prefix = (p for p in extra(net) if p is not net.actor.gain.weight and p is not net.actor.gain.bias)
    payload = flat(chain(prefix, net.actor.gain.parameters(), net.control.parameters()))
    if not np.isfinite(base).all() or not np.isfinite(payload).all():
        raise ValueError("权重非有限")
    head = struct.pack("<4sIII", b"MJA4", 0, len(base), len(payload))
    buf = base.tobytes()+payload.tobytes()
    fnv = 2166136261
    for x in head+buf:
        fnv = ((fnv ^ x)*16777619) & 0xffffffff
    tmp = path.with_suffix(".mja.tmp")
    tmp.write_bytes(head+struct.pack("<I", fnv)+buf)
    tmp.replace(path)
    return path


def build(cpp=False):
    WORK.mkdir(parents=True, exist_ok=True)
    cc = shutil.which("g++" if cpp else "gcc")
    lang = "c++17" if cpp else "c11"
    path = WORK/f"probe_{lang}_{os.getpid()}_{perf_counter_ns()}.{('dll' if sys.platform=='win32' else 'so')}"
    flags = ["-std="+lang, "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-sequence-point",
             "-ffp-contract=off", "-fstack-usage", "-shared"]
    if cpp:
        flags.extend(["-x", "c++"])
    if sys.platform != "win32":
        flags.append("-fPIC")
    env = dict(os.environ, TEMP=str(WORK), TMP=str(WORK), TMPDIR=str(WORK))
    subprocess.run([cc, *flags, str(C_DIR/"duplex_probe.c"), "-o", str(path), "-lm"],
                   env=env, cwd=WORK, check=True)
    lib = ct.CDLL(str(path))
    lib.d_load.argtypes = [ct.c_char_p]
    lib.d_sizes.argtypes = [PTR]
    lib.d_init.argtypes = [PTR, PTR]
    lib.d_obs.argtypes = [PTR, PTR]
    lib.d_push.argtypes = [PTR, ct.c_char_p, ct.c_int, ct.c_float, ct.c_int]
    lib.d_poll.argtypes = [PTR, PTR, ct.c_int]
    for func in (lib.d_step, lib.d_debug, lib.d_status):
        func.argtypes = [PTR, PTR]
        func.restype = None
    lib.d_sizes.restype = None
    lib.sizes = np.zeros(5, np.int32)
    lib.d_sizes(lib.sizes.ctypes.data)
    assert tuple(lib.sizes[3:]) == (28, 12)
    lib.version = subprocess.check_output([cc, "--version"], text=True).splitlines()[0]
    lib.flags = flags
    return lib


class Native:
    def __init__(self, lib, previous=None):
        self.lib = lib
        self.handle = ct.create_string_buffer(int(lib.sizes[1]))
        self.action = (ct.c_int*3)()
        self.state = (ct.c_int*7)()
        self.buf = ct.create_string_buffer(3)
        self.debug = np.zeros(831, np.float32)
        if previous is not None:
            previous = np.ascontiguousarray(previous, dtype=np.float32)
            assert previous.size == 50
        if not lib.d_init(self.handle, None if previous is None else previous.ctypes.data):
            raise ValueError("权重未加载")

    def observe(self, x):
        if x.nbytes != self.lib.sizes[2] or x.dtype != np.float32 or not x.flags.c_contiguous:
            raise ValueError("观测布局不符")
        if not self.lib.d_obs(self.handle, x.ctypes.data):
            raise ValueError("观测无效")

    def push(self, data, dt, final=False):
        if not self.lib.d_push(self.handle, data, len(data), dt, final):
            raise ValueError("输入块无效")

    def step(self):
        self.lib.d_step(self.handle, self.action)
        return tuple(self.action)

    def poll(self, cap=3):
        n = self.lib.d_poll(self.handle, self.buf, cap)
        assert n in (0, 3)
        return self.buf.raw[:n]

    def status(self):
        self.lib.d_status(self.handle, self.state)
        return tuple(self.state)

    def values(self):
        self.lib.d_debug(self.handle, self.debug.ctypes.data)
        return self.debug.copy()


def durations(times):
    data = np.asarray(times)*1.e-6
    return dict(n=len(times), median_ms=float(np.median(data)), p95_ms=float(np.percentile(data, 95)),
                p99_ms=float(np.percentile(data, 99)), max_ms=float(data.max()),
                under_05_ms=float((data < .5).mean()))


@torch.no_grad()
def parity(lib, net, pool, count=24):
    windows = consecutive(pool, 5)[:count]
    lines = sum(groups("反馈留出.txt"), [])
    assert len(windows) == count
    errors = {}
    totals = dict(obs=0, chunk=0, poll=0, emitted_bytes=0, yields=0, step=0)
    def compare(s, c):
        assert s.step_action() == c.step()
        assert c.status() == (s.mode, s.epoch, s.yields, s.cursor, int(s.context is not None), int(s.opened), 1)
        ref = torch.cat((s.frame.h, s.frame.z, s.policy.macro, s.policy.micro, s.policy.gates,
                         s.policy.point, s.value[:, None], s.post.h, s.post.z, s.memory.slow,
                         s.memory.prev, s.net.predict(s.frame.z, s.memory.prev),
                         s.preview.h, s.preview.z, s.control, s.logits), 1).numpy()[0]
        actual = c.values()
        delta = np.abs(actual-np.append(ref, np.float32(s.margin)))
        assert np.isfinite(delta).all()
        lo = 0
        for name, end in (("before",192), ("macro_micro_gate",226), ("point",246), ("value",247),
                          ("post",439), ("memory",553), ("predict",617), ("partial",809),
                          ("control",814), ("text_logits",830), ("margin",831)):
            errors[name] = max(errors.get(name, 0.), float(delta[lo:end].max()))
            lo = end
        totals["step"] += 1
    def poll(s, c):
        y = c.poll()
        assert y == s.poll_text_chunk()
        y.decode("utf8", "strict")
        totals["emitted_bytes"] += len(y)
        totals["poll"] += 1
        compare(s, c)
        return y
    for i, ids in enumerate(windows):
        s = Session(net)
        c = Native(lib, pool["previous"][ids[0]])
        data = lines[i%len(lines)].encode()
        for j, idx in enumerate(ids):
            b = select(pool, slice(int(idx), int(idx)+1))
            if j == 2:
                b["dt"] = b["dt"].clone()
                b["dt"][:, 0] = .03125
                from train import prepare
                prepare(net, b)
            x = inputs(b)[0]
            s.push_obs(b)
            c.observe(x)
            totals["obs"] += 1
            compare(s, c)
            if j == 0:
                for _ in range(4):
                    poll(s, c)
            if j in (0, 1, 3):
                parts = {0: [(data[:1],.003,False),(data[1:7],.017,False)],
                         1: [(data[7:],.113,True)],
                         3: [(lines[-1-i%len(lines)].encode(),.007,True)]}[j]
                for piece, dt, end in parts:
                    c.push(piece, dt, end)
                    s.push_utf8_chunk(piece, dt, end)
                    totals["chunk"] += 1
                    compare(s, c)
            for _ in range(21 if j==4 else 2):
                if not poll(s, c):
                    break
        totals["yields"] += s.yields
    assert totals["yields"] >= count
    return dict(**totals, max_abs=errors, maximum=max(errors.values()), compiler=lib.version,
                flags=lib.flags, bytes=dict(zip(("net","session","input","status","action"), map(int,lib.sizes))))


if __name__ == "__main__":
    net = read_duplex(DEST/"inference.pt")
    path = export_duplex(net, DEST/"unified_duplex.mja")
    pool, _ = dataset(net, "confirm")
    for cpp in (False, True):
        lib = build(cpp)
        assert lib.d_load(os.fsencode(path))
        print(parity(lib, net, pool), flush=True)
