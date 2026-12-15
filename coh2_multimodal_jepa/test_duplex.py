import os
from copy import deepcopy

import cpu4
import numpy as np
import pytest
import torch

from barge import barge, utterance
from checks_duplex import audit, gradient_paths
from data import select
from duplex import read_duplex, SPEAK, CONTINUE, YIELD_BARGE_IN, PIVOT_ACK
from events import Session
from fit_duplex import DEST, WORK
from native_duplex import Native, inputs, build, export_duplex, parity
from replay import dataset, consecutive, sha, PUB
from shadow_duplex import shadow
from verify_duplex import read, gate_checks


@pytest.fixture(scope="module")
def example():
    assert os.environ["OMP_NUM_THREADS"]==os.environ["MKL_NUM_THREADS"]=="4"
    assert torch.get_num_threads()==4
    net = read_duplex(DEST/"inference.pt")
    d, _ = dataset(net, "confirm")
    rows = consecutive(d, 5)[0]
    return net, d, [select(d,slice(int(i),int(i)+1)) for i in rows]


def test_shared_paths(example):
    net, d, _ = example
    b = select(d,slice(0,128))
    a = audit(net,b)
    assert a["trainable"] == 497108
    assert a["augmented_overlap"] == 0 and a["embedding_layers"] == 0
    metrics = gradient_paths(net,b)
    assert metrics["disconnected_without_straight_through"]
    for loss in ("input_grounding","prefix_continuation_probe","motor","stream_text","yield"):
        norms = metrics["norms"][loss]
        assert min(norms.values())>0 and all(x in norms for x in ("motor","action","loop","route"))


def test_causal_independent_clocks_and_partial_bytes(example):
    net, _, b = example
    whole, slow, fast = [Session(net) for _ in range(3)]
    text = "先抢油点".encode()
    for s in (whole,slow,fast):
        assert s.step_action()==(-1,-1,-1)
        s.push_obs(b[0])
        assert s.mode == SPEAK
        for _ in range(3):
            assert len(s.poll_text_chunk().decode())==1 and s.mode==CONTINUE
    before = whole.step_action()
    for s,dt in ((slow,.15),(fast,.001)):
        s.push_utf8_chunk(text[:1],dt)
        assert s.mode==YIELD_BARGE_IN and s.yields==1 and not s.poll_text_chunk()
        s.push_utf8_chunk(text[1:7],dt)
        assert s.step_action()==before and not s.poll_text_chunk()
    assert not torch.allclose(slow.preview.h,fast.preview.h)
    for s in (whole,slow,fast):
        s.push_obs(b[1])
        assert s.step_action()==whole.step_action()
    whole.push_utf8_chunk(text,.25,True)
    for s in (slow,fast):
        s.push_utf8_chunk(text[7:],.003,True)
        assert s.mode==PIVOT_ACK and s.epoch==2
        torch.testing.assert_close(s.memory.slow,whole.memory.slow)
        assert s.step_action()==whole.step_action()
    history = slow.memory.h.clone()
    for _ in range(30):
        assert slow.step_action()==fast.step_action()
        slow.poll_text_chunk()
    assert torch.equal(history,slow.memory.h)
    for s in (slow,fast):
        s.push_obs(b[2])
    assert torch.equal(slow.memory.h,fast.memory.h)
    assert slow.step_action()==fast.step_action()


def test_learned_turn_actually_controls_output(example):
    net, _, b = example
    copy = deepcopy(net)
    s = Session(copy)
    s.push_obs(b[0])
    assert s.poll_text_chunk()
    with torch.no_grad():
        copy.control[-1].weight.zero_()
        copy.control[-1].bias.zero_()
        copy.control[-1].bias[CONTINUE] = 10.
    s.push_utf8_chunk("先".encode(),.01)
    assert s.mode==CONTINUE and s.yields==0
    # Muting this actor changes the state seen by the learned controller.
    x = Session(net)
    x.push_obs(b[0])
    flags = torch.tensor([[1.,0.,0.,0.,0.]])
    assert not torch.allclose(x.control, net.turn(x.post,x.memory.slow,0*x.memory.prev,flags))


def test_preobservation_and_input_rollback(example):
    net, _, b = example
    s = Session(net)
    line = "先拿油点".encode()
    s.push_utf8_chunk(line[:1],0.)
    for invalid in (b"A", b"\xc0", b"\x80", b"\x80\x80\xed\xa0\x80"):
        with pytest.raises(ValueError):
            s.push_utf8_chunk(invalid,.01,True)
        assert s.tail==line[:1]
    s.push_utf8_chunk(line[1:],.01,True)
    s.push_obs(b[0])
    t = Session(net)
    t.push_obs(b[0])
    t.push_utf8_chunk(line,.01,True)
    assert torch.equal(s.memory.slow,t.memory.slow)
    assert s.step_action()==t.step_action()
    for packet in ("hello", "あ", "Ａ", "가"):
        with pytest.raises(ValueError):
            s.push_utf8_chunk(packet.encode(), .01, True)
    for dt in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            s.push_utf8_chunk(line,dt,True)
    assert s.step_action()==t.step_action()


@pytest.fixture(scope="module", params=(False,True), ids=("C11","CPP17"))
def native(request,example):
    net, d, b = example
    lib = build(request.param)
    path = export_duplex(net,WORK/"pytest.mja")
    assert path.read_bytes()==(DEST/"unified_duplex.mja").read_bytes()
    with pytest.raises(ValueError):
        export_duplex(net,PUB/"forbidden.mja")
    blob = path.read_bytes()
    bad = WORK/"bad4.mja"
    for raw in (blob[:-2], blob+b"!", b"MJA3"+blob[4:], blob[:220]+bytes([blob[220]^1])+blob[221:]):
        bad.write_bytes(raw)
        assert not lib.d_load(os.fsencode(bad))
    assert lib.d_load(os.fsencode(path))
    return lib


def test_native_every_event(native, example):
    net,d,_ = example
    m = parity(native, net, d, 12)
    assert m["maximum"]<1.e-4 and m["yields"]>=12 and m["emitted_bytes"]>0


def test_native_boundaries(native,example):
    _,_,b = example
    s = Native(native,b[0]["previous"])
    assert s.step()==(-1,-1,-1)
    obs = inputs(b[0])[0]
    s.observe(obs)
    saved = s.handle.raw
    assert not s.poll(2) and s.handle.raw==saved
    for packet in (b"",b"X",b"\xf0\x90\x80\x80",b"\xed\xa0\x80",b"\xe4",b"\xe4\x80",
                   "Ａ".encode(),"我".encode()*33):
        with pytest.raises(ValueError):
            s.push(packet,.05,True)
        assert s.handle.raw==saved
    for invalid in (float("nan"), 0., -1.,float("inf")):
        x = obs.copy()
        x[208] = invalid
        with pytest.raises(ValueError):
            s.observe(x)
        assert s.handle.raw==saved
    assert s.poll()
    line = "给我拿油".encode()
    for byte in line:
        s.push(bytes([byte]),.0001)
        assert not s.poll()
    s.push(b"",0.,True)
    assert s.status()[0]==PIVOT_ACK
    assert utterance(s)
    assert np.isfinite(s.values()).all()


def test_native_barge_and_latency(native,example):
    r = barge(native,example[1],cap=12)
    assert r["total"]["yield_rate"]>=.98 and r["total"]["next_rate"]>=.85
    assert r["total"]["utf8_rate"]==r["total"]["no_jitter_rate"]==1
    assert r["total"]["split_equal_rate"]==r["nonblocking"]==1
    assert max(r["latency"][k]["median_ms"] for k in ("read","active_obs","final"))<.5


def test_frozen_evidence_and_hard_gates():
    r = read(DEST/"metrics.json")
    assert r["phase2_metrics"]==sha(PUB/"metrics.json")
    assert r["all_passed"] and all(gate_checks(r).values())
    for seed, data in r["seeds"].items():
        suffix = "" if seed=="42" else "_"+seed
        assert data["fit"]["weights"]==sha(DEST/f"inference{suffix}.pt")
        assert data["binary"]["sha256"]==sha(DEST/f"unified_duplex{suffix}.mja")
    trace = DEST/"duplex_trace_demo.json"
    assert sha(trace)==r["trace_sha256"]
    demo = read(trace)
    assert demo["summary"]==r["shadow"]
    assert [f["tick"] for f in demo["frames"]]==list(range(1007))
    assert sum(int(e["squad"]>=0) for f in demo["frames"] for e in f["events"])==5520
    assert all(b"".join(bytes.fromhex(p["hex"]) for p in t["chunks"]).decode()==t["user"]
               for t in demo["interrupts"])
