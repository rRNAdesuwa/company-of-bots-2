"""Compare C11/C++17 and the offline reference without private recordings."""
import os

import cpu4
import numpy as np
import pytest
import torch
from torch import nn

from data import arrays, select
from duplex import Duplex
from events import Session
from fit_duplex import WORK
from native_duplex import Native, inputs, build, export_duplex
from replay import PUB
from train import prepare


@pytest.fixture(scope="module")
def example():
    torch.manual_seed(42)
    net = Duplex().eval()
    assert not any(isinstance(layer, nn.Embedding) for layer in net.modules())
    d = {k: torch.from_numpy(v) for k, v in arrays(5).items()}
    for name in ("mx", "sx", "pf"):
        d[name].normal_(std=.2)
    for name in ("mmask", "smask", "pmask"):
        d[name].fill_(True)
    d["point_order"] = torch.zeros(5, dtype=torch.int64)
    with torch.no_grad():
        prepare(net, d)
    return net, d, [select(d, slice(i, i+1)) for i in range(5)]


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
    assert path.stat().st_size == 2381960
    with pytest.raises(ValueError):
        export_duplex(net,PUB/"forbidden.mja")
    blob = path.read_bytes()
    bad = WORK/"bad4.mja"
    for raw in (blob[:-2], blob+b"!", b"MJA3"+blob[4:], blob[:220]+bytes([blob[220]^1])+blob[221:]):
        bad.write_bytes(raw)
        assert not lib.d_load(os.fsencode(bad))
    assert lib.d_load(os.fsencode(path))
    return lib


def test_steps_and_fragments(native, example):
    net, _, frames = example
    reference = Session(net)
    binding = Native(native, frames[0]["previous"])
    assert binding.step() == reference.step_action()
    for frame in frames:
        reference.push_obs(frame)
        binding.observe(inputs(frame)[0])
        assert binding.step() == reference.step_action()
        text = "先拿油点".encode()
        for i, part in enumerate((text[:1], text[1:5], text[5:])):
            reference.push_utf8_chunk(part, .01, i == 2)
            binding.push(part, .01, i == 2)
            assert binding.step() == reference.step_action()
            assert np.isfinite(binding.values()).all()
        assert binding.poll() == reference.poll_text_chunk()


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
