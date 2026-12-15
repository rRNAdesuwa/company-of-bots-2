"""Independent compliance, gradient reachability and action intervention checks."""
import ast
import re

import torch
from torch import nn

from audit import Monitor
from data import select
from fit_stream import language
from legacy import ROOT
from polish import rich_class, references_all
from replay import CORPUS, groups, sha
from stream import packets, signal


def corpus_audit():
    rows={}
    for path in sorted(CORPUS.glob("*.txt")):
        lines=groups(path.name)
        flat=[v for row in lines for v in row]
        assert all(flat) and all(not re.search("[a-zA-Z]",line) for line in flat)
        packets(flat)
        rows[path.name]=dict(groups=len(lines),fields=len(flat),sha256=sha(path))
    train=sum(groups("反馈训练.txt"),[])
    test=sum(groups("反馈留出.txt"),[])
    other=sum(groups("攻略.txt"),[])+references_all()
    assert len(set(train))==len(train) and len(set(test))==len(test)
    assert not set(train+other).intersection(test)
    assert all(len(g)==4 for g in groups("攻略.txt"))
    assert all(len(row)==6 for row in groups("反馈留出.txt"))
    assert len(set(references_all()))==40
    assert all(0x3000<=ord(c)<0xb000 for s in references_all() for c in s)
    return dict(files=rows,train=len(train),held=len(test),intersections=0,latin=0)


def compliance(net,b):
    source=(ROOT/"stream.py").read_text(encoding="utf8")
    tree=ast.parse(source)
    banned={"embedding","embeddingbag","embedding_bag","one_hot","from_pretrained","tokenize",
            "index_select","take","take_along_dim","vocab","re","lookup","splitlines","open",
            "read_text","replace","startswith","endswith","find","search","match","decode"}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Name,ast.Attribute,ast.alias)):
            name=node.id if isinstance(node,ast.Name) else node.attr if isinstance(node,ast.Attribute) else node.name
            assert name.lower() not in banned or (isinstance(node,ast.Name) and name=="match"),name
        assert not isinstance(node,(ast.Dict,ast.DictComp,ast.JoinedStr))
        if isinstance(node,ast.Subscript) and isinstance(node.slice,(ast.Name,ast.Attribute)):
            assert ast.unparse(node)=="d[name]"
    c=(ROOT/"c_runtime/mj3.h").read_text(encoding="utf8")
    assert not re.search(r"strstr|strcmp|strncmp|sprintf|strcat|\[\s*(byte|payload|code)\s*\]",c)
    assert not any(isinstance(m,(nn.Embedding,nn.EmbeddingBag)) for m in net.modules())
    assert {key for key,_ in net.named_buffers()} == {"online.center","online.scale","target.center","target.scale"}
    raw=packets(["油点在哪儿"]*len(b["tick"]))
    with torch.no_grad(), Monitor() as mon:
        memory,p,ix,post,v=net.tick(b,None,raw)
        net.voice.generate(post)
        net.tick(b,memory)
    forbidden=[op for op in mon.seen if "embedding" in op or op in
               ("aten::index","aten::index_select","aten::take","aten::one_hot")]
    assert not forbidden,forbidden
    word=torch.arange(0x3000,0xb000)
    pkt=torch.stack((224+(word>>12),128+((word>>6)&63),128+(word&63)),1)
    recovered=((signal(pkt)[:,:16]>0)*(1<<torch.arange(16))).sum(1)
    assert torch.equal(word,recovered)
    return dict(embedding_layers=0,prohibited=forbidden,output_patterns=len(word),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                base=sum(p.numel() for p in net.base.parameters()),
                target=sum(p.numel() for p in net.target.parameters()),
                buffers_online=sum(b.numel() for b in net.online.buffers()),
                components={name:sum(p.numel() for p in m.parameters()) for name,m in net.named_children()},
                corpus=corpus_audit())


def gradient_audit(net,b):
    memory,policy,ix,post,_=net.tick(b,straight=True)
    raw=packets(references_all())[rich_class(b,ix,memory.prev)]
    ce=language(net,post,raw)
    paths=[net.actor.motor.weight,net.action.weight,net.write.weight,net.online.field.weight,
           net.online.route.weight,net.online.loop.weight]
    grads=torch.autograd.grad(ce,paths)
    result={key:float(g.norm()) for key,g in zip(("motor","action","write","field","router","loop"),grads)}
    # Re-run without a straight-through path. Discrete selection now has zero gradient.
    _,_,_,cut,_=net.tick(b,straight=False)
    assert torch.autograd.grad(language(net,cut,raw),net.actor.motor.weight,allow_unused=True)[0] is None
    assert torch.equal(cut.h,post.h)
    raw=packets(["先争星"]*len(ix))
    mem,*_=net.tick(b,None,raw,straight=True)
    for _ in range(3):
        mem,p,*_=net.tick(b,mem,None,straight=True)
    grad=torch.autograd.grad(p.micro.square().mean(),net.sensory.weight)[0]
    result["fourth_step_to_sensor"]=float(grad.norm())
    assert all(0<v<float("inf") for v in result.values())
    return dict(norms=result,hard_path_without_straight_through=None)

