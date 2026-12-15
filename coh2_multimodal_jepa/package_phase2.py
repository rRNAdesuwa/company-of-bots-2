"""Offline supplement, artifact audit and publication inside this subdirectory only."""
from collections import Counter
import json
import platform
import shutil
import sys

import numpy as np
import torch

from broadcast import margins, MIN_MARGIN
from checks_stream import compliance, gradient_audit
from data import select
from fit_stream import restore, configuration
from legacy import ROOT
from model import Policy
from polish import references_all, rich_class
from replay import DIR, PUB, WARM, sha, write, dataset, manifest, consecutive
from score_stream import metrics, summary
from train import distributions
from verify_multimodal_jepa import protection_snapshot


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@torch.no_grad()
def broadcast_scores(net,pool):
    refs=[s.encode() for s in references_all()]
    n=hits=spoken=safe=han=0
    examples=[]
    seen=set()
    count=Counter()
    for i in range(0,len(pool["tick"]),512):
        b=select(pool,slice(i,i+512))
        mem,_,ix,post,_=net.tick(b)
        lines=net.voice.generate(post)
        confidence=margins(net.voice,post,lines)
        cls=rich_class(b,ix,mem.prev)
        for j,line in enumerate(lines):
            n+=1
            accepted=float(confidence[j])>=MIN_MARGIN
            correct=line==refs[int(cls[j])]
            spoken+=int(accepted)
            hits+=int(correct)
            safe+=int(accepted and correct)
            sentence=line.decode("utf8","strict")
            han+=int(bool(sentence) and all(0x4e00<=ord(c)<=0x9fff or c=="。" for c in sentence))
            if accepted:
                count[sentence]+=1
                key=(int(b["episode"][j]), int(ix[j,1]),int(ix[j,0]))
                if key not in seen and int(ix[j,2])>=0:
                    seen.add(key)
                    examples.append(dict(**summary(b,j,ix),line=sentence,exact=correct,
                                         confidence=float(confidence[j])))
    return dict(n=n,all_exact_n=hits,strings_only_han_and_period=han,margin=MIN_MARGIN,spoken=spoken,
                accepted_correct=safe,accepted_exact=safe/max(spoken,1),coverage=spoken/n,
                distinct=len(count),examples=examples,top=count.most_common(10))


@torch.no_grad()
def sequence_test(net,d):
    w=consecutive(d,12)
    rows=w[torch.randperm(len(w),generator=torch.Generator().manual_seed(127))[:512]]
    mem=None
    result=[]
    refs=[x.encode() for x in references_all()]
    for ids in rows.T:
        b=select(d,ids)
        mem,p,ix,post,_=net.tick(b,mem)
        lines=net.voice.generate(post)
        label=rich_class(b,ix,mem.prev)
        valid=(b["choice"]>=0).all(1)
        result.append(dict(joint=float((ix[valid]==b["choice"][valid]).all(1).float().mean()),
                        exact=sum(line==refs[int(y)] for line,y in zip(lines,label))/len(lines),
                        n=len(ids),full_n=int(valid.sum())))
    return result


def publish():
    torch.set_num_threads(1)
    PUB.mkdir(exist_ok=True)
    net=restore(DIR/"polished_42.pt")
    results=read(DIR/"scores.json")
    assert results["episodes"]==manifest()
    for key,entry in results["runs"].items():
        if key.startswith("v1_"):
            continue
        arm,seed=key.split("_")
        assert configuration(int(seed),1400,96,arm,450)==entry["config"]
        assert sha(DIR/(key+".pt"))==entry["weights"]
    meta=read(DIR/"polished_42.json")
    assert meta["parent"]==results["runs"]["closed_42"]["weights"]
    assert meta["weights"]==sha(DIR/"polished_42.pt")
    assert meta["source"]==sha(ROOT/"polish.py")
    native=read(DIR/"native.json")
    assert native["sha256"]==sha(DIR/"unified.mja")
    reference=read(DIR.parent/"protected_phase2.json") if (DIR.parent/"protected_phase2.json").exists() else None
    snap=protection_snapshot()
    # Training depends only on the V1 files and pinned GYM2 snapshots, never the live DLL.
    # Record any concurrent rebuild explicitly. Do not restore or modify the live bridge.
    if reference is not None:
        for item in ("soviet_lnn_moe.bin","ostheer_lnn_moe.bin"):
            assert reference[item]==snap[item],item
        if reference!=snap:
            print("WARNING: live bridge changed during offline work",flush=True)
    results.update(phase=2,calibration=meta,native=native,protected=snap,
                   protected_before=reference,before_equal=reference==snap,environment=dict(platform=platform.platform(),
                   torch=str(torch.__version__),python=sys.version,numpy=np.__version__,
                   cpu_threads=1,device="cpu",cuda_allocated=0),
                   scores_broadcast={},frozen={},sequence_no_text={})
    for fold in ("confirm","test","v1test"):
        d,_=dataset(net,fold)
        if fold=="confirm":
            b=select(d,slice(0,128))
            results["compliance"]=compliance(net,b)
            results["gradient_audit"]=gradient_audit(net,b)
        p=Policy(d["prior"][:,:30],d["prior"][:,30:],d["point_prior"],d["value_target"]*0)
        results["frozen"][fold]=metrics(distributions(p,d)[0],d)
        results["sequence_no_text"][fold]=sequence_test(net,d)
        s=results["scores_broadcast"][fold]=broadcast_scores(net,d)
        assert s["all_exact_n"]==results["comments"][fold]["exact_n"]
        print(fold, s["n"],s["spoken"],s["accepted_exact"],s["coverage"],s["strings_only_han_and_period"],flush=True)
    results["test_log_sha256"]=sha(PUB/"pytest.log")
    results["archive_sha256"]=sha(PUB/"replay.zip")
    results["files"]={str(p.relative_to(ROOT)):sha(p) for p in [
        *sorted(ROOT.glob("*.py")),*sorted((ROOT/"c_runtime").glob("*.h")),
        *sorted((ROOT/"c_runtime").glob("*.c")),ROOT/"episodes.json"]}
    results["protected_end"]=end=protection_snapshot()
    for item in ("soviet_lnn_moe.bin","ostheer_lnn_moe.bin"):
        assert end[item]==snap[item]
    results["before_equal"]=reference==snap==end
    for a,b in (("polished_42.pt","inference.pt"),("polished_42.json","calibration.json"),("unified.mja","unified.mja")):
        shutil.copyfile(DIR/a,PUB/b)
    write(PUB/"metrics.json",results)


if __name__=="__main__":
    publish()

