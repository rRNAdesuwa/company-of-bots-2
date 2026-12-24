"""Readout-only action interventions. No state, policy, or encoder parameter updates."""
import time
import torch
from data import select

from replay import DIR, CORPUS, dataset, groups, sha, write, spoken_class, consecutive
from stream import packets, greedy


def references_all():
    return [r[0] for path in ("解说.txt","联动解说.txt") for r in groups(path)]


def rich_class(b, ix, act):
    old = spoken_class(b, ix, act)
    ma, mi = ix[:, 0], ix[:, 1]
    sign = b["mx"][:,0,43].sign().long()+1
    k = torch.where((mi==0) & ((ma==11)|(ma==5)),
                    24+6*(old>=12)+3*(ma==5)+sign, old)
    k = torch.where((old>=9)&(old<=11)&((ma==11)|(ma==5)),36+(ma==5).long(),k)
    k = torch.where((mi==0) & (ma==9),38,k)
    return torch.where((mi==0) & (ma==10),39,k)


@torch.no_grad()
def calibration_set(net,d):
    cache = []
    def capture(b,post,ix,a):
        cache.append((post.h,post.z,rich_class(b,ix,a)))
    for i in range(0,len(d["tick"]),512):
        b=select(d,slice(i,i+512))
        state=net.online.observe(b["field"][:,0],b["dt"][:,0])
        mem,_,ix,post,_=net.tick(b)
        capture(b,post,ix,mem.prev)
        # Legal orders at the same state. Points of unobserved orders are unknown.
        for order in (0,1,2,4,10,11,3,5,6,7,9):
            legal=b["smask"][:,order]
            if not legal.any():
                continue
            sub=select(b,legal)
            row=type(state)(*(x[legal] for x in state))
            act=mem.prev[legal].clone()
            alt=ix[legal].clone()
            alt[:,1]=order
            alt[:,2]=-1
            act[:,19:47]=0
            act[:,19+order]=1
            changed=net.commit(row,act,mem.slow[legal],sub["field"][:,0])
            capture(sub,changed,alt,act)
    # Include states reached from the model's own previous decisions.
    windows=consecutive(d,4)[:4096]
    for split in windows.split(512):
        mem=None
        for j in split.T:
            b=select(d,j)
            mem,_,ix,post,_=net.tick(b,mem)
            capture(b,post,ix,mem.prev)
    return tuple(torch.cat(x) for x in zip(*cache))


def refine(seed, pool, steps=1800):
    from fit_stream import restore, language
    from stream import Frame
    path=DIR/f"closed_{seed}.pt"
    dest=DIR/f"polished_{seed}.pt"
    net=restore(path)
    start=time.perf_counter()
    h,z,labels=calibration_set(net,pool)
    refs=packets(references_all())
    counts=torch.bincount(labels,minlength=len(refs))
    print("refine", seed, counts,flush=True)
    gen=torch.Generator().manual_seed(seed+203)
    weights=counts[labels].float()**(-.56)
    bank=torch.multinomial(weights,steps*128,replacement=True,generator=gen).view(steps,-1)
    optim=torch.optim.AdamW(net.voice.parameters(),lr=.002,foreach=True)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00015)
    for step,ids in enumerate(bank):
        post=Frame(h[ids],z[ids],None)
        optim.zero_grad(set_to_none=True)
        loss=language(net,post,refs[labels[ids]])
        loss.backward()
        optim.step()
        lr.step()
        if (step+1)%300==0:
            print(seed,step+1,float(loss.detach()),round(time.perf_counter()-start,2),flush=True)
    original=restore(path)
    for name,x in net.state_dict().items():
        if not name.startswith("voice."):
            assert torch.equal(x,original.state_dict()[name])
    torch.save(dict(format="MJA3",weights=net.state_dict(),faction=0),dest)
    write(dest.with_suffix(".json"),dict(parent=sha(path),steps=steps,seed=seed,
          weights=sha(dest),counts=counts.tolist(),source=sha(CORPUS.parent/"polish.py"),
          extra=sha(CORPUS/"联动解说.txt"),seconds=time.perf_counter()-start))


if __name__=="__main__":
    from fit_stream import restore
    torch.set_num_threads(1)
    pool,_=dataset(restore(DIR/"closed_42.pt"),"train")
    refine(42,pool)

