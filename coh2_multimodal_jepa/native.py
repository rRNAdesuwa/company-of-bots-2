"""Compile and run isolated numerical oracles inside outputs only."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

import data
from evaluate import latency
from export import export, flat
from legacy import CHECKPOINTS, ROOT, FULL
from model import Unified, pack
from train import OUT, prepare

P = ct.c_void_p
C_DIR = ROOT / "c_runtime"


def build():
    cc = shutil.which("gcc")
    if not cc:
        raise FileNotFoundError("add MinGW gcc to PATH before running the native audit")
    OUT.mkdir(exist_ok=True)
    ext = ".dll" if sys.platform == "win32" else ".so"
    dest = OUT / ("mj_probe_"+str(os.getpid())+ext)
    compiler = subprocess.check_output([cc, "--version"], text=True).splitlines()[0]
    flags = ["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-sequence-point",
             "-ffp-contract=off", "-shared"]
    if sys.platform != "win32":
        flags.append("-fPIC")
    subprocess.run([cc, *flags, str(C_DIR/"reference.c"), str(C_DIR/"probe.c"),
                    "-o", str(dest), "-lm"], check=True, cwd=OUT,
                   env={**os.environ, "TMP": str(OUT), "TEMP": str(OUT), "TMPDIR": str(OUT)})
    lib = ct.CDLL(str(dest))
    lib.oracle_load.argtypes = [ct.c_char_p, P]
    lib.oracle_eval.argtypes = [P, P, P, P, ct.c_float, P, ct.c_int, P]
    lib.oracle_eval.restype = None
    lib.probe_load.argtypes = [ct.c_char_p]
    lib.probe_control.argtypes = [P, ct.c_int, ct.c_char_p, ct.c_int, ct.c_int, P, ct.c_int, P]
    lib.probe_base.argtypes = lib.probe_control.argtypes
    return lib, compiler


def ptr(x):
    assert x.dtype == torch.float32 and x.device.type == "cpu" and x.is_contiguous()
    return x.data_ptr()


@torch.no_grad()
def legacy_parity(lib, checkpoint, d):
    net = Unified(checkpoint).eval()
    c_flat = np.zeros(FULL, np.float32)
    assert lib.oracle_load(os.fsencode(checkpoint), c_flat.ctypes.data)
    np.testing.assert_array_equal(flat(net.base.packed()), c_flat)
    mx, sx, hm, hs, pf = (d["mx"][:, 0], d["sx"][:, 0], d["hm"], d["hs"], d["pf"])
    dt = d["dt"][:, 0]
    field, prior = net.preprocess(mx, sx, hm, hs, dt)
    state = net.online.observe(field, dt)
    policy = net.control(state, d["previous"], prior, pf, net.base.points(field[:, 164:], pf),
                         data=pack(["汉字"]*len(dt)))
    actual = torch.cat((field[:, 100:], policy.macro, policy.micro, policy.point), -1).numpy()
    expected = np.zeros_like(actual)
    for i in range(len(dt)):
        lib.oracle_eval(ptr(mx[i]), ptr(sx[i]), ptr(hm[i]), ptr(hs[i]), float(dt[i, 0]),
                        ptr(pf[i]), pf.size(1), expected[i].ctypes.data)
    err = np.abs(actual-expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    return dict(n=len(dt), native_weights_equal=True, faction=net.meta.faction,
                generation=net.meta.generation, hidden=float(err[:, :108].max()),
                macro=float(err[:, 108:138].max()), micro=float(err[:, 138:154].max()),
                point=float(err[:, 154:].max()))


def stress_observations(n=96):
    g = torch.Generator().manual_seed(9876)
    d = data.synthetic(n, 876)
    for key in ("mx", "sx", "hm", "hs", "pf"):
        d[key].normal_(generator=g).mul_(3 if key in ("mx", "sx", "pf") else .6)
    d["dt"] = torch.linspace(-.5, 9, n)[:, None, None].expand(n, 3, 1)
    return d


@torch.no_grad()
def runtime_parity(lib, net, d, name="unified.mja", faction=0):
    mja = export(net, faction, name)
    assert lib.probe_load(os.fsencode(mja)) == 1
    n = min(64, len(d["mx"]))
    d = prepare(net, data.select(d, slice(0, n)))
    dt, field = d["dt"][:, 0], d["field"][:, 0]
    h0 = torch.randn((n, 64), generator=torch.Generator().manual_seed(99))*.1
    h0[::2].zero_()
    state = net.online.observe(field, dt, h0)
    goal = net.online.sequence(d["field"], d["dt"]).z[:, 2]
    prompts = ["", "油量？", "比分？", "造工兵，占远油点。", "抢近点。", "地\x00中"]
    prompts = [prompts[i%len(prompts)] for i in range(n)]
    text = pack(prompts)
    heard = net.online.listen(state, text)
    replies = net.generate(state, text, 32)
    inputs = torch.cat((d["mx"][:, 0], d["sx"][:, 0], d["hm"], d["hs"], dt,
                        h0, d["previous"], goal, d["pf"].flatten(1)), 1).contiguous()
    count = d["pf"].size(1)
    buf = np.zeros(216+count, dtype=np.float32)
    reply = np.zeros(32, dtype=np.uint8)
    matches = 0
    errors = {}
    for use_goal in (False, True):
        end = goal if use_goal else heard.z
        p = net.actor(state.z, end-state.z, net.action(d["previous"]),
                      d["prior"], d["pf"], d["point_prior"])
        expected = torch.cat((state.h, state.z, heard.z, p.macro, p.micro, p.point,
                              p.value[:, None], net.byte_logits(heard),
                              net.predict(state.z, d["previous"])), 1).numpy()
        obs = np.empty_like(expected)
        for i in range(n):
            raw = prompts[i].encode()
            size = lib.probe_control(ptr(inputs[i]), count, raw, len(raw), int(use_goal),
                                     buf.ctypes.data, 1, reply.ctypes.data)
            assert 0 <= size <= 32
            if not use_goal:
                matches += int(reply[:size].tobytes() == replies[i])
            obs[i] = buf
        np.testing.assert_allclose(obs, expected, atol=5e-4, rtol=2e-5)
        errors["goal" if use_goal else "text"] = float(np.abs(obs-expected).max())
    row = ptr(inputs[0])
    dest = buf.ctypes.data

    def bench(message, goal_flag):
        arg = message.encode()
        return latency(lambda: lib.probe_control(row, count, arg, len(arg), goal_flag, dest, 0, None), 500)

    legacy = latency(lambda: lib.probe_base(row, count, b"", 0, 0, dest, 0, None), 500)
    return dict(n=n, errors=errors, reply_matches=matches, bytes=mja.stat().st_size, points=count,
                legacy=legacy, autonomous=bench("", 0),
                full_goal=bench("", 1), full_zh=bench(prompts[3], 0),
                messages=prompts[3:4])


def native_audit(net, measured=None, name="unified.mja"):
    lib, compiler = build()
    stress = stress_observations()
    result = dict(compiler=compiler)
    for faction in ("soviet", "ostheer"):
        path = CHECKPOINTS / (faction+"_lnn_moe.bin")
        result[faction] = legacy_parity(lib, path, stress)
    if measured is not None:
        result["soviet_traj"] = legacy_parity(lib, CHECKPOINTS/"soviet_lnn_moe.bin",
                                             data.select(measured, slice(0, 256)))
    result["runtime"] = runtime_parity(lib, net, measured if measured is not None else stress, name)
    return result
