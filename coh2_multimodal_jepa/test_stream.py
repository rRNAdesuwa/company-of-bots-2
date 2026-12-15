import os
import cpu4
import numpy as np
import pytest
import torch

from broadcast import margins
from checks_stream import compliance, gradient_audit
import data
from fit_stream import restore, objective, Grounding
from legacy import ROOT
from native_stream import build_stream, save_mja3, invoke, inputs, initial, parity
from replay import OUT, PUB, WARM, manifest, consecutive, conditions, targets
from run_stream import demo_stream
from stream import Stream, packets, signal, greedy, Loop, Choice
from train import prepare


@pytest.fixture(scope="module")
def sample():
    torch.set_num_threads(4)
    net=restore(PUB/"inference.pt")
    path=OUT/next(row["path"] for row in manifest() if row["set"]=="train")
    d,_=data.real(path,911,raw=True)
    d["episode"]=torch.zeros_like(d["tick"])
    d["point_order"]=torch.where(d["pmask"].any(1),d["choice"][:,1],-1)
    ii=consecutive(d,4)[:32]
    b=prepare(net,data.select(d,ii.flatten().unique()))
    return net,b,path


def test_phase2_audit(sample):
    net,b,_=sample
    res=compliance(net,b)
    assert res["trainable"]==490924 and res["embedding_layers"]==0
    assert res["corpus"]["intersections"]==0
    assert all(x>0 for x in gradient_audit(net,b)["norms"].values())


def test_packet_boundaries(sample):
    net,b,_=sample
    with pytest.raises(ValueError):
        packets(["单","a"])
    x=packets(["","撤退","油"])
    assert (signal(x)[0]==0).all() and (signal(x)[2,1]==0).all()
    assert torch.equal(signal(x)[1,0], signal(packets(["撤"]))[0,0])
    s=net.online.observe(b["field"][:3,0],b["dt"][:3,0])
    assert (net.listen(s,x)[0]==0).all()
    post=net.tick(data.select(b,slice(0,3)))[3]
    a=net.voice.teacher(post,packets(["先争星"]*3))
    c=net.voice.teacher(post,packets(["先争油"]*3))
    torch.testing.assert_close(a[:,:3],c[:,:3])
    assert (margins(net.voice,post,['あ'.encode()]*3)==0).all()
    for y in net.voice.generate(post):
        assert len(y)%3==0 and y.decode("utf8").encode()==y


def test_decisions_do_not_see_labels_points_or_future(sample):
    net,b,_=sample
    with torch.no_grad():
        old,p,ix,post,value=net.tick(b)
        changed={k:v.clone() for k,v in b.items()}
        changed["field"][:,1:]=30
        for name in ("gates","choice","action","value_target","pf","pbias","point_prior","point_order"):
            changed[name].fill_(-1)
        mem,q,iy,_,v=net.tick(changed)
        assert torch.equal(value,v)
        assert torch.equal(p.micro,q.micro) and torch.equal(p.macro,q.macro)
        assert torch.equal(ix[:,:2],iy[:,:2])
        assert (iy[:,2]==-1).all() and not mem.prev[:,31:47].any()
        assert torch.equal(net.tick(b,None,packets([""]*len(ix)))[3].h,post.h)


def test_memory_overwrite_decay_and_feedback(sample):
    net,d,_=sample
    b=data.select(d,slice(0,8))
    with torch.no_grad():
        m,*_=net.tick(b,None,packets(["先拿油点"]*8))
        t,p,ix,post,_=net.tick(b,m,None)
        torch.testing.assert_close(t.slow,m.slow*(-b["dt"][:,0]/24).exp())
        reset=Loop(m.h,0*m.slow,m.prev)
        assert not torch.allclose(net.tick(b,reset)[1].micro,p.micro)
        cmd=packets(["撤退"]*8)
        assert torch.equal(net.tick(b,m,cmd)[0].slow,net.tick(b,reset,cmd)[0].slow)
        before=t.h.clone()
        net.voice.generate(post)
        assert torch.equal(before,t.h)
        alt=net.commit(net.online.observe(b["field"][:,0],b["dt"][:,0],m.h),
                       -t.prev,t.slow,b["field"][:,0])
        assert not torch.allclose(alt.h,post.h)
        assert net.voice.generate(alt)!=net.voice.generate(post)


def test_phase2_fit_and_control(sample):
    _,pool,_=sample
    torch.manual_seed(11)
    net=Stream(WARM)
    net.normalize(pool["field"][:,0])
    aux=Grounding(pool,11)
    assert conditions(pool).shape[1]==24
    for arm in ("action","closed"):
        net.zero_grad(set_to_none=True)
        loss,_=objective(net,pool,torch.arange(24),None if arm=="action" else aux,4,arm)
        assert torch.isfinite(loss)
        loss.backward()
        assert (net.sensory.weight.grad is None)==(arm=="action")
        assert net.actor.motor.weight.grad.norm()>0
        assert all(p.grad is None for p in net.base.parameters())
        assert all(p.grad is None for p in net.target.parameters())
    assert len(targets(pool))==5


def test_phase2_contiguous_demo(sample):
    net,b,path=sample
    r=demo_stream(net,path,"去抢油点",0,4)
    assert len(set(x["squad"] for x in r["frames"]))==1
    assert all(a["tick"]+1==c["tick"] and a["intent_norm"]>c["intent_norm"]>0
               for a,c in zip(r["frames"],r["frames"][1:]))
    assert all(f["intent_norm"]==0 for f in demo_stream(net,path)["frames"])
    assert len(consecutive(b,4))>=32
    assert len({r["sha256"] for r in manifest()})==len(manifest())


@pytest.mark.parametrize("cpp",[False,True])
def test_stream_abi(tmp_path,sample,cpp):
    net,b,_=sample
    dest=save_mja3(net,OUT/"test3.mja")
    assert dest.read_bytes()==(PUB/"unified.mja").read_bytes()
    with pytest.raises(ValueError):
        save_mja3(net,ROOT.parent/"bad.mja")
    lib=build_stream(cpp)
    raw=dest.read_bytes()
    assert raw[:4]==b"MJA3"
    path=tmp_path/"invalid.mja"
    for bad in (raw[:-4],raw+b"!",raw[:232]+bytes([raw[232]^1])+raw[233:],b"MJA2"+raw[4:]):
        path.write_bytes(bad)
        assert not lib.stream_load(os.fsencode(path))
    assert lib.stream_load(os.fsencode(dest))
    assert parity(lib,net,b,rows=12)["reply_exact"]==60
    x,m=inputs(b)[0],initial(b)[0]
    for bad in (b"x",b"\xed\xa0\x80",b"\xe0\x80\x80",b"\xe4\x80"):
        with pytest.raises(ValueError):
            invoke(lib,x,m,bad)
    assert len(invoke(lib,x,m,b"",cap=5)[1]) in (0,3)
