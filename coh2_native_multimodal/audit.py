"""Architecture and behavioral checks. Scope is the shipped model and C inference code."""
import ast
import re

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from legacy import ROOT
from model import signals


class Monitor(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seen = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen.add(func._schema.name)
        return func(*args, **(kwargs or {}))


def inspect_source(source):
    tree = ast.parse(source)
    banned = {"embedding", "embeddingbag", "embedding_bag", "one_hot", "from_pretrained",
              "index_select", "lookup", "tokenize", "take", "take_along_dim", "vocab", "bpe"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute, ast.alias)):
            name = node.id if isinstance(node, ast.Name) else (
                node.attr if isinstance(node, ast.Attribute) else node.name)
            assert name.lower().split(".")[-1] not in banned, ast.unparse(node)
        if isinstance(node, (ast.Dict, ast.DictComp)):
            raise AssertionError("dictionary in model path")
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 128:
            raise AssertionError("unexpected large literal")
        if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Name, ast.Attribute)):
            assert ast.unparse(node) in ("result[j]", "p[e]", "dataset['reply'][ids]",
                                         "inputs[ids]", "net.state_dict()[key]"), ast.unparse(node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "gather":
                assert ast.unparse(node.func.value) in ("scores", "experts")


def no_embedding(net):
    for name in ("model.py", "legacy.py", "reply.py"):
        inspect_source((ROOT/name).read_text(encoding="utf-8"))
    c = (ROOT/"c_runtime"/"mj.h").read_text(encoding="utf-8")
    assert not re.search(r"\[\s*(?:256|byte|token)\s*\]", c)
    assert not any(isinstance(m, (nn.Embedding, nn.EmbeddingBag)) for m in net.modules())
    assert not list(net.named_buffers())
    for name, p in net.named_parameters():
        assert not any(k >= 256 for k in p.shape), (name, p.shape)
    # Direct dispatch trace on every possible byte. Only Top-2 expert gathers are allowed.
    inputs = torch.arange(256)[:, None]
    with torch.no_grad(), Monitor() as monitor:
        s = net.online.observe(torch.zeros(256, 208), torch.ones(256, 1))
        tactile = signals(inputs)
        heard = net.online.listen(s, inputs)
        out = net.control(s, torch.zeros(256, 50), torch.zeros(256, 46),
                          torch.zeros(256, 2, 16), torch.zeros(256, 2), data=inputs)
        net.byte_logits(heard)
        assert torch.isfinite(out.macro).all()
    assert tactile[:, 0, 24:32].unique(dim=0).size(0) == 256
    forbidden = [op for op in monitor.seen if "embedding" in op or op in {
        "aten::index", "aten::index_select", "aten::take", "aten::one_hot"}]
    assert not forbidden, forbidden
    return dict(modules=sum(1 for _ in net.modules()), prohibited_ops=forbidden,
                embedding_layers=0, byte_patterns=256, signal_width=tactile.size(-1),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                frozen_legacy=sum(p.numel() for p in net.base.parameters()),
                ema=sum(p.numel() for p in net.target.parameters()))
