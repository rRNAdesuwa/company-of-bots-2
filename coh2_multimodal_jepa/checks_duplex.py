"""Functional gradients and operator audits for the actual streaming scheduler."""
import ast
import re

import cpu4
import torch
from torch import nn
from torch.nn import functional as F

from audit import Monitor
from checks_stream import compliance
from data import select
from duplex import YIELD_BARGE_IN
from events import Session
from fit_duplex import SEEDS, training_inputs
from fit_stream import language, motor_loss
from polish import references_all, rich_class
from replay import ROOT, groups
from stream import packets, categorical


def inspect_inference():
    banned = {"embedding", "embeddingbag", "embedding_bag", "one_hot", "from_pretrained",
              "lookup", "tokenize", "index_select", "take", "take_along_dim", "vocab",
              "find", "startswith", "endswith", "replace", "match", "search", "decode", "re"}
    for filename in ("duplex.py", "events.py"):
        tree = ast.parse((ROOT/filename).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Attribute, ast.alias)):
                x = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else node.name
                assert x.lower().split(".")[-1] not in banned, x
            assert not isinstance(node, (ast.Dict, ast.DictComp))
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Name):
                assert ast.unparse(node) == "data[i]"
    c = (ROOT/"c_runtime/mja_duplex.h").read_text(encoding="utf8")
    assert not re.search(r"strstr|strcmp|strncmp|sprintf|strcat|malloc|calloc|sleep|mutex|\[\s*(byte|payload|code)\s*\]", c)
    assert "m3_say(" not in c and not re.search("[\u4e00-\u9fff]", c)


def audit(net, b):
    inspect_inference()
    result = compliance(net, b)
    assert not any(isinstance(m, (nn.Embedding, nn.EmbeddingBag)) for m in net.modules())
    held = set(sum(groups("反馈留出.txt"), []))
    assert len(held) == 60
    for seed in SEEDS:
        _, bank = training_inputs(seed)
        assert not held.intersection(bank)
    result["augmented_overlap"] = 0
    first = select(b, slice(0,1))
    with Monitor() as mon:
        s = Session(net)
        s.push_obs(first)
        s.poll_text_chunk()
        raw = "先拿油点".encode()
        s.push_utf8_chunk(raw[:5], .01)
        s.step_action()
        s.push_utf8_chunk(raw[5:], .08, True)
        s.poll_text_chunk()
        s.push_obs(first)
    ops = [k for k in mon.seen if "embedding" in k or k in {
        "aten::index", "aten::take", "aten::one_hot", "aten::index_select"}]
    assert not ops, ops
    result["event_forbidden"] = ops
    result["deployment"] = result["trainable"]+result["base"]
    return result


def gradient_paths(net, b):
    # These are training phrases. Explicitly split after the first scalar. Score
    # grounded language by the requested action, and test a next-character probe too.
    n = len(b["tick"])
    raw = packets(["先抢油点" if j%2 else "去铺地" for j in range(n)])
    state = net.observe(b)
    prefix = net.accumulate(raw[:, :1])
    partial = net.integrate(state, prefix, dt=.043)
    stats = net.accumulate(raw[:, 1:], prefix)
    # Half-life is inside the 0..19.2 s training range. Fresh high-margin
    # decisions can round the float32 straight-through softmax to exactly 1.
    cue = .5*net.intent(state, stats)
    mem, p, ix, post, _ = net.decide(state, cue, b["previous"], b, True)
    # Grounding loss without a separate intent classifier.
    label = torch.where(torch.arange(n)%2==1, 1, 2)
    ok = b["smask"].gather(1, label[:,None]).flatten()
    assert ok.any()
    lang = -categorical(p, b, temperature=.85)[1].gather(1,label[:,None]).flatten()[ok].mean()
    fresh = net.actor(state.z, 2*cue, net.action(b["previous"]), b)
    fresh_loss = -categorical(fresh, b, temperature=8.)[1].gather(1, label[:, None]).flatten()[ok].mean()
    refs = packets(references_all())[rich_class(b, ix, mem.prev)]
    caption = language(net, post, refs)
    flags = torch.tensor([[0., 1., 1., 1., 0.]]).expand(n, -1)
    control = F.cross_entropy(net.turn(post, partial.z, mem.prev, flags),
                              torch.full((n,), YIELD_BARGE_IN))
    # A second decision traverses the action copy, recurrent field and slow intent.
    _, q, _, _, _ = net.tick(b, mem, straight=True)
    act = motor_loss(q, b)
    _, _, _, evidence, _ = net.decide(state, net.intent(state, prefix), b["previous"], b, True)
    continuation = language(net, evidence, raw[:, 1:])
    paths = dict(field=net.online.field.weight, loop=net.online.loop.weight,
                 route=net.online.route.weight, experts=net.online.experts.weight,
                 action=net.action.weight, motor=net.actor.motor.weight,
                 sensor=net.sensory.weight, hear=net.hear.weight)
    result = {}
    for name, loss in (("input_grounding",lang), ("fresh_grounding_soft",fresh_loss),
                       ("prefix_continuation_probe",continuation),
                       ("motor",act), ("stream_text",caption), ("yield",control)):
        grads = torch.autograd.grad(loss, list(paths.values()), retain_graph=True)
        norms = {k:float(g.norm()) for k,g in zip(paths, grads)}
        assert all(0 < v < float("inf") for v in norms.values()), (name, norms)
        result[name] = norms
    # Negative control: cut the straight-through edge, keep the hard forward unchanged.
    hard, _, _, cut, _ = net.decide(state, cue, b["previous"], b, False)
    assert torch.equal(cut.h, post.h)
    for loss in (language(net, cut, refs), net.turn(cut, partial.z, hard.prev, flags).sum()):
        assert torch.autograd.grad(loss, paths["motor"], allow_unused=True, retain_graph=True)[0] is None
    return dict(norms=result, disconnected_without_straight_through=True)
