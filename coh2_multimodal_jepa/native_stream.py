"""MJA3 exporter and independent C11 / C++17 conformance test for Phase 2."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch

from broadcast import margins, MIN_MARGIN
from data import select
from export import flat
from fit_stream import restore
from legacy import ROOT
from replay import DIR, PUB, consecutive, dataset, sha, write
from stream import Loop, greedy, packets

PTR = ct.c_void_p
C_DIR = ROOT/"c_runtime"


def extra(net):
    yield net.online.center
    yield net.online.scale
    for layer in (net.online,net.action,net.actor,net.value,net.predictor,net.sensory,
                  net.hear,net.write,net.focus,net.voice):
        yield from layer.parameters()


def save_mja3(net, path):
    if path.suffix != ".mja" or not path.resolve().is_relative_to(ROOT):
        raise ValueError("use a local .mja file")
    if net.meta and net.meta.faction != 0:
        raise ValueError("only Soviet weights in this version")
    base, w = flat(net.base.packed()),flat(extra(net))
    if not (np.isfinite(base).all() and np.isfinite(w).all()):
        raise ValueError("nonfinite weights")
    head = struct.pack("<4sIII",b"MJA3",0,len(base),len(w))
    payload=base.tobytes()+w.tobytes()
    checksum=2166136261
    for x in head+payload:
        checksum=((checksum^x)*16777619)&0xffffffff
    tmp=path.with_suffix(".mja.tmp")
    tmp.write_bytes(head+struct.pack("<I",checksum)+payload)
    tmp.replace(path)
    return path


def build_stream(cpp=False):
    DIR.mkdir(exist_ok=True)
    cc=shutil.which("g++" if cpp else "gcc")
    if not cc:
        raise FileNotFoundError("GCC toolchain required")
    lang="c++17" if cpp else "c11"
    ext=".dll" if sys.platform=="win32" else ".so"
    path=DIR/("mja3_"+lang+"_"+str(os.getpid())+ext)
    flags=["-std="+lang,"-O3","-Wall","-Wextra","-Werror","-Wno-sequence-point",
           "-ffp-contract=off","-fstack-usage","-shared"]
    if cpp:
        flags.extend(["-x","c++"])
    if sys.platform!="win32":
        flags.append("-fPIC")
    env=dict(os.environ,TEMP=str(DIR),TMP=str(DIR),TMPDIR=str(DIR))
    subprocess.run([cc,*flags,str(C_DIR/"stream_probe.c"),"-o",str(path),"-lm"],
                   env=env,cwd=DIR,check=True)
    lib=ct.CDLL(str(path))
    lib.stream_load.argtypes=[ct.c_char_p]
    lib.stream_sizes.argtypes=[PTR]
    lib.stream_sizes.restype=None
    lib.stream_probe.argtypes=[PTR,PTR,ct.c_char_p,ct.c_int,PTR,PTR,PTR,ct.c_int]
    lib.sizes=np.zeros(5,np.int32)
    lib.stream_sizes(lib.sizes.ctypes.data)
    lib.version=subprocess.check_output([cc,"--version"],text=True).splitlines()[0]
    lib.flags=flags
    return lib


def inputs(b):
    arr=torch.cat((b["mx"][:,0],b["sx"][:,0],b["hm"],b["hs"],b["dt"][:,0],
                   b["mbias"],b["sbias"],b["mmask"],b["smask"],b["gmask"],
                   b["pf"].flatten(1),b["pbias"],b["pmask"],b["point_order"][:,None]),1)
    return np.ascontiguousarray(arr.numpy(),dtype=np.float32)


def initial(b):
    return np.ascontiguousarray(torch.cat((torch.zeros(len(b["tick"]),192),b["previous"]),1).numpy())


def invoke(lib, x, mem, raw, goal=None, diagnostics=True, speak=True, cap=60):
    out=np.empty(523,np.float32) if diagnostics else None
    buf=np.empty(60,np.uint8) if speak else None
    assert mem.nbytes==lib.sizes[1] and x.nbytes==lib.sizes[2] and cap<=60
    n=lib.stream_probe(x.ctypes.data,mem.ctypes.data,raw,len(raw),
                      goal.ctypes.data if goal is not None else None,
                      out.ctypes.data if diagnostics else None,buf.ctypes.data if speak else None,cap)
    if n<0:
        raise ValueError("bad packet or uninitialized model")
    return out,buf[:n].tobytes() if speak else b""


@torch.no_grad()
def parity(lib,net,pool,rows=64):
    windows=consecutive(pool,4)[:rows]
    n=len(windows)
    assert n>0
    prompts=("","先把油给我拿下","工兵先造","就脚下这片","打正面","去争星吧","拿普通地块","要跑就跑近的")
    errors={}
    byte_matches=0
    runs=0
    for goal_mode in (False,True):
        sequence=windows[:,:1] if goal_mode else windows
        mem=None
        for t,indices in enumerate(sequence.T):
            b=select(pool,indices)
            x=inputs(b)
            if t==0:
                c_mem=initial(b)
            state=net.online.observe(b["field"][:,0],b["dt"][:,0],None if mem is None else mem.h)
            texts=[prompts[i%len(prompts)] if t==0 and not goal_mode else "" for i in range(n)]
            if goal_mode:
                goal=net.online.sequence(b["field"],b["dt"]).z[:,2].contiguous()
                policy=net.actor(state.z,goal-state.z,net.action(b["previous"]),b)
                ix,act=greedy(policy,b)
                slow=torch.zeros_like(state.z)
                post=net.commit(state,act,slow,b["field"][:,0])
                mem=Loop(post.h,slow,act)
                value=net.value(state.z).squeeze(1)
            else:
                goal=None
                mem,policy,ix,post,value=net.tick(b,mem,packets(texts))
            initial_logits=net.voice.teacher(post,packets([""]*n))[:,0]
            expected=torch.cat((state.h,state.z,policy.macro,policy.micro,policy.gates,policy.point,
                                value[:,None],ix,post.h,post.z,net.predict(state.z,mem.prev),
                                initial_logits),1).numpy()
            replies=net.voice.generate(post)
            expected=np.concatenate((expected,margins(net.voice,post,replies).numpy()[:,None]),axis=1)
            actual=np.empty_like(expected)
            for i,message in enumerate(texts):
                arr=goal[i].numpy() if goal is not None else None
                actual[i],line=invoke(lib,x[i],c_mem[i],message.encode(),arr)
                byte_matches+=int(line==replies[i])
                runs+=1
            np.testing.assert_array_equal(actual[:,522]>=MIN_MARGIN,expected[:,522]>=MIN_MARGIN)
            np.testing.assert_array_equal(actual[:,247:250],expected[:,247:250])
            np.testing.assert_allclose(actual,expected,atol=1.5e-4,rtol=1.e-5)
            py_mem=torch.cat(mem,1).numpy()
            np.testing.assert_allclose(c_mem,py_mem,atol=5e-5,rtol=1.e-5)
            for k,a,end in (("before",0,192),("policy",192,247),("post",250,442),
                            ("predict",442,506),("logits",506,522),("margin",522,523)):
                errors[k]=max(errors.get(k,0.),float(np.abs(actual-expected)[:,a:end].max()))
            errors["memory"]=max(errors.get("memory",0.),float(np.abs(py_mem-c_mem).max()))
    assert byte_matches==runs
    return dict(calls=runs,reply_exact=byte_matches,max_abs=errors,
                compiler=lib.version,flags=lib.flags,net_bytes=int(lib.sizes[0]),
                loop_bytes=int(lib.sizes[1]),input_bytes=int(lib.sizes[2]),result_bytes=int(lib.sizes[3]),
                online_payload_bytes=int(lib.sizes[4]))


def benchmark(lib,pool,n=1000):
    b=select(pool,slice(0,n))
    x=inputs(b)
    mem=initial(b)
    result={}
    prompt="这边缺油，帮我把油点拿回来。"
    for kind,raw,cap in (("direct",b"",0),("feedback",prompt.encode(),0),("comment",b"",60)):
        times=[]
        sizes=[]
        buf=np.empty(60,np.uint8)
        dest=buf.ctypes.data if cap else None
        for i in range(-40,n):
            row,history=x[i].ctypes.data,mem[i].copy()
            ptr=history.ctypes.data
            start=perf_counter_ns()
            size=lib.stream_probe(row,ptr,raw,len(raw),None,None,dest,cap)
            dt=perf_counter_ns()-start
            assert size>=0
            if i>=0:
                times.append(dt*1.e-6)
                sizes.append(size)
        result[kind]=dict(n=n,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                          output_bytes_mean=float(np.mean(sizes)),input_bytes=len(raw))
    result["message"]=prompt
    return result


def verify_native(net,pool):
    path=save_mja3(net,DIR/"unified.mja")
    report={"sha256":sha(path),"bytes":path.stat().st_size}
    for cpp in (False,True):
        lib=build_stream(cpp)
        assert lib.stream_load(os.fsencode(path))
        report["cpp17" if cpp else "c11"]=parity(lib,net,pool)
        if not cpp:
            report["latency"]=benchmark(lib,pool)
    return report


if __name__=="__main__":
    torch.set_num_threads(1)
    net=restore(DIR/"polished_42.pt")
    pool,_=dataset(net,"confirm")
    result=verify_native(net,pool)
    write(DIR/"native.json",result)
    print(result)

