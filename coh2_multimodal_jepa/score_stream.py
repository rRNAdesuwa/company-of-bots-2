"""No training, no live session. Metrics are conditional on the available GYM2 candidates."""
from collections import Counter
import json
from statistics import mean

import torch

from data import select
from export import load_model
from fit_stream import restore, configuration
from legacy import ROOT
from model import intents, pack
from replay import (WARM, DIR, OUT, CORPUS, PUB, sha, write, groups, dataset, targets,
                    spoken_class, consecutive, manifest)
from sadl import geometry, sadl
from polish import rich_class, references_all
from stream import Stream, Choice, categorical, greedy, packets
from train import distributions, actor_args

SEEDS = (42,73)
ARMS = ("action","closed","shuffled")
LABELS = ("macro", "micro", "point", "contact", "retreat")


def avg(x):
    return float(x.float().mean()) if x.numel() else None


def aggregate(rows):
    if isinstance(rows[0],dict):
        return {k:aggregate([row[k] for row in rows]) for k in rows[0]}
    return mean(rows) if all(x is not None for x in rows) else None


def metrics(cats,d):
    label = d["choice"]
    valid = label >= 0
    complete = valid.all(1)
    correct = torch.stack([x.argmax(-1) for x in cats],1) == label
    lp = torch.stack([x.gather(1,y.clamp_min(0)[:,None]).squeeze(1)
                      for x,y in zip(cats,label.T)],1)
    result = dict(joint=avg(correct.all(1)[complete]),joint_n=int(complete.sum()),
                  nll=avg(-lp[complete].sum(1)))
    for i,name in enumerate(("macro","micro","point")):
        result[name] = avg(correct[valid[:,i],i])
        result[name+"_nll"] = avg(-lp[valid[:,i],i])
    return result


@torch.no_grad()
def score(net,d):
    seq = net.online.sequence(d["field"],d["dt"])
    z = seq.z[:,0]
    future = net.target.sequence(d["field"][:,:2],d["dt"][:,:2]).z[:,1]
    err = (net.predict(z,d["action"])-future).square().mean()
    _,_,balance = sadl(seq.h[:,0],z)
    local,goal = intents(z,seq.z[:,1],seq.z[:,2])
    results = dict(n=len(z),mse=float(err), normalized_mse=float(err/future.var(0, correction=0).mean()),
                   copy_mse=avg((z-future).square()),
                   permuted_action_mse=avg((net.predict(z,d["action"].roll(1,0))-future).square()),
                   h=geometry(seq.h[:,0]),z=geometry(z),sadl={k:float(v) for k,v in balance.items()})
    for name,m in (("local",local),("goal2",goal),("direct",torch.zeros_like(z)),
                   ("swap_goal",seq.z[:,2].roll(1,0)-z)):
        if isinstance(net,Stream):
            p = net.actor(z,m,net.action(d["previous"]),d)
            v = net.value(z).squeeze(1)
            cats = categorical(p,d)
        else:
            p = net.actor(z,m,*actor_args(net,d))
            v = p.value
            cats = distributions(p,d)[0]
        results[name] = metrics(cats,d)
        if name == "direct":
            results.update(value_mse=avg((v-d["value_target"]).square()),
                           value_mae=avg((v-d["value_target"]).abs()),
                           zero_value_mse=avg(d["value_target"].square()))
        if name != "swap_goal":
            results[name]["episodes"] = {}
            for e in d["episode"].unique():
                keep = d["episode"] == e
                results[name]["episodes"][str(int(e))] = metrics([x[keep] for x in cats],
                                                               {"choice": d["choice"][keep]})
    return results


def summary(d,i,ix):
    x = d["mx"][i,0]
    s = d["sx"][i,0]
    pt = int(ix[i,2])
    row = dict(episode=int(d["episode"][i]),tick=int(d["tick"][i]),seconds=round(float(d["time"][i]),2),
               squad=int(d["squad"][i]),mp=round(float(x[0])*500),fuel=round(float(x[1])*150),
               vp=[round(float(v)*500) for v in x[7:9]],stars_delta=round(float(x[43])*3),
               hp=round(float(s[2]),3),choice=ix[i].tolist())
    if pt >= 0:
        pf = d["pf"][i,pt]
        row["point"] = dict(kind=("胜点","油点","弹药点")[int(pf[:3].argmax())] if pf[:3].sum() else "普通地",
                            distance=round(float(pf[4])*250,1), enemy=bool(pf[3]))
    return row


@torch.no_grad()
def commentary(net,d,rich=True):
    reference = [x.encode() for x in references_all()]
    classify = rich_class if rich else spoken_class
    ok = valid = count = changed = swapped_ok = nonempty = 0
    examples, bad, hist = {}, [], Counter()
    by_class = Counter()
    for start in range(0,len(d["tick"]),512):
        b = select(d,slice(start,start+512))
        memory,p,ix,post,_ = net.tick(b)
        lines = net.voice.generate(post)
        labels = classify(b,ix,memory.prev)
        # Intervene only on the selected order at the same state. Clear stale point features.
        flip = torch.where(ix[:,1] == 0, 2, 0)
        replacement = memory.prev.clone()
        replacement[:,19:31] = (flip[:,None]==torch.arange(12)).float()
        replacement[:,31:47] = 0.
        alt_ix = torch.stack((ix[:,0],flip,torch.full_like(flip,-1)),1)
        alt_labels = classify(b,alt_ix,replacement)
        base = net.online.observe(b["field"][:,0],b["dt"][:,0])
        alt = net.voice.generate(net.commit(base,replacement,memory.slow,b["field"][:,0]))
        for i,(line,target,other,alt_target) in enumerate(zip(lines,labels.tolist(),alt,alt_labels.tolist())):
            count += 1
            changed += int(other!=line)
            swapped_ok += int(other==reference[alt_target])
            nonempty += int(len(line)>0)
            try:
                t = line.decode("utf8","strict")
                valid += 1
            except UnicodeDecodeError:
                t = line.hex()
            hit = line==reference[target]
            ok += hit
            hist[t] += 1
            by_class[target] += 1
            if target not in examples or (not hit and len(bad)<10):
                row = dict(**summary(b,i,ix), generated=t,expected=reference[target].decode(),
                           bytes_hex=line.hex(),exact=hit)
                examples.setdefault(target,row)
                if not hit and len(bad)<10:
                    bad.append(row)
    return dict(n=count,utf8=valid/count,nonempty=nonempty/count,exact=ok/count,exact_n=ok,
                action_flip_changed=changed/count,action_flip_exact=swapped_ok/count,
                distinct=len(hist),unique_reference_classes=len(by_class),top=hist.most_common(25),
                examples=list(examples.values()),errors=bad)


def step_v1(net,b,mem,text):
    old,prev = mem if mem else (None,b["previous"])
    state = net.online.observe(b["field"][:,0],b["dt"][:,0],old)
    p = net.control(state,prev,b["prior"],b["pf"],b["point_prior"],data=text)
    cats,gates = distributions(p,b)
    # Recover choices from masked log probabilities (temperature > 0).
    q = Choice(*cats,gates)
    ix, act = greedy(q,b)
    return (state.h,act), cats, ix


@torch.no_grad()
def obedience(net,d,horizon=4,cap=256):
    # Windows must be contiguous, both targets legal at every tick. Cross every chosen
    # start with both directions. Same six hold-out phrase pairs across all arms.
    phrases = groups("反馈留出.txt")
    w = consecutive(d,horizon)
    results = {}
    for k,(axis,ok,lo,hi) in enumerate(targets(d)):
        valid = w[ok[w].all(1)]
        if not len(valid):
            results[LABELS[k]] = dict(eligible=0)
            continue
        draw = torch.randperm(len(valid),generator=torch.Generator().manual_seed(8911+k))
        take = valid[draw[:cap]]
        n = len(take)
        inputs = [phrases[2*k+j][i%len(phrases[2*k+j])] for j in (0,1) for i in range(n)]
        net2 = isinstance(net,Stream)
        text = (packets if net2 else pack)(inputs+[""]*n)
        mem = None
        hits,probs,controls,opposite,available,choices = [],[],[],[],[],[]
        for j,rows in enumerate(take.T):
            b = select(d,rows.repeat(3))
            raw = text if j==0 else None
            if net2:
                mem,p,ix,_,_ = net.tick(b,mem,raw)
                cats = categorical(p,b)
            else:
                mem,cats,ix = step_v1(net,b,mem,raw)
            pa,pb,base = cats[axis].exp().chunk(3)
            target = torch.cat((lo[rows],hi[rows]))
            def at(x):
                return x.gather(1,target[:,None]).squeeze(1)
            both = torch.cat((pa,pb))
            hits.append(both.argmax(1)==target)
            probs.append(at(both))
            controls.append(at(torch.cat((base,base))))
            opposite.append(at(torch.cat((pb,pa))))
            available.append(ix[:2*n,axis]>=0)
            choices.append(ix[:2*n])
        hit,p,u,r,avail = [torch.stack(x,1) for x in (hits,probs,controls,opposite,available)]
        ix = torch.stack(choices,1)
        stats = dict(eligible=len(valid),windows=n,trials=2*n,
                     episodes=sorted(set(d["episode"][take[:,0]].tolist())),
                     unique_squads=len(set(zip(d["episode"][take[:,0]].tolist(),d["squad"][take[:,0]].tolist()))),
                     steps=[dict(top1=avg(h),p=avg(y),untreated_p=avg(a),lift=avg(y-a),vs_swap=avg(y-o),
                                 available=avg(v),usable_hit=avg(v & h))
                            for h,y,a,o,v in zip(hit.T,p.T,u.T,r.T,avail.T)],
                     all_steps=avg(hit.all(1)),all_steps_usable=avg((hit & avail).all(1)),
                     mean_later=avg(hit[:,1:]),mean_lift=avg(p-u))
        stats["by_phrase"] = []
        stats["examples"] = []
        for sentence in dict.fromkeys(inputs):
            match = torch.tensor([s==sentence for s in inputs])
            i = int(torch.where(match)[0][0])
            stats["by_phrase"].append(dict(text=sentence,n=int(match.sum()),first=avg(hit[match,0]),
                                           later=avg(hit[match,1:]),lift=avg((p-u)[match])))
            rows = take[i%n]
            stats["examples"].append(dict(text=sentence,episode=int(d["episode"][rows[0]]),
                squad=int(d["squad"][rows[0]]),t=d["time"][rows].tolist(),choice=ix[i].tolist(),
                target=(lo if i<n else hi)[rows].tolist(),p=p[i].tolist(),without=u[i].tolist()))
        results[LABELS[k]] = stats
    return results


def tables(report):
    result = {}
    for fold, test in report["scores"].items():
        result[fold]={}
        for arm in ("v1",*ARMS):
            result[fold][arm]=aggregate([test[f"{arm}_{seed}"] for seed in SEEDS])
    return result


def evaluate():
    torch.set_num_threads(1)
    report = dict(schema=3,episodes=manifest(),scores={},runs={},prompts={},comments={},
                  alignment=json.loads((DIR/"alignment.json").read_text(encoding="utf8")))
    for fold in ("confirm","test","v1test"):
        pool,info = dataset(Stream(WARM),fold)
        print(fold,len(pool["tick"]),flush=True)
        scores = report["scores"][fold] = {}
        for arm in ("v1",*ARMS):
            for seed in SEEDS:
                key = f"{arm}_{seed}"
                if arm=="v1":
                    path = OUT/f"multimodal_{seed}.pt"
                    meta = json.loads((ROOT/"verified/metrics.json").read_text(encoding="utf8"))
                    assert sha(path)==meta["runs"][path.stem]["fit"]["model_sha"]
                    net = load_model(path)
                    report["runs"][key] = dict(weights=sha(path))
                else:
                    path = DIR/(key+".pt")
                    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
                    assert meta["config"] == configuration(seed,1400,96,arm,450)
                    assert meta["weights"] == sha(path)
                    net = restore(path)
                    report["runs"][key] = meta
                m = scores[key] = score(net,pool)
                print(key,*[round(v,6) for v in (m["mse"],m["normalized_mse"],m["value_mse"],
                      m["local"]["joint"],m["goal2"]["joint"],m["direct"]["joint"],m["direct"]["nll"])],flush=True)
                if key in ("v1_42","closed_42","closed_73"):
                    feedback = obedience(net,pool)
                    report["prompts"][fold+"_"+key]=feedback
                    print("prompt", {k:(v["eligible"],round(v.get("mean_later",0),3)) for k,v in feedback.items()},flush=True)
                if key=="closed_42":
                    before=commentary(net,pool,True)
                    report["comments"][fold+"_before"]=before
                    improved=restore(DIR/"polished_42.pt")
                    for name,tensor in net.state_dict().items():
                        if not name.startswith("voice."):
                            assert torch.equal(tensor,improved.state_dict()[name])
                    result=commentary(improved,pool)
                    report["comments"][fold]=result
                    print("comment", result["n"],result["exact"],result["action_flip_exact"],flush=True)
                    if fold=="confirm":
                        report["long"]=obedience(net,pool,horizon=12)
        write(DIR/"progress.json",report)
    report["means"]=tables(report)
    write(DIR/"scores.json",report)


if __name__=="__main__":
    evaluate()

