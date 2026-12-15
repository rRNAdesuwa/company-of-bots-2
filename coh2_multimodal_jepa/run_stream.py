"""Offline continuous multi-frame controller. Feedback is delivered once, at frame zero."""
import argparse
import json
from pathlib import Path
import torch
import data
from broadcast import margins, MIN_MARGIN
from fit_stream import restore
from replay import PUB, OUT, consecutive, manifest, write
from score_stream import summary
from stream import packets
from train import prepare


@torch.no_grad()
def demo_stream(net, path, message="", row=0, frames=4):
    if frames<1 or row<0:
        raise ValueError("正整数帧数，行号从零开始")
    d,meta=data.real(path,911,raw=True)
    if meta["faction"]!=0:
        raise ValueError("当前权重只用于苏军")
    d["episode"]=torch.full_like(d["tick"],meta["episode_id"])
    d["point_order"]=torch.where(d["pmask"].any(1),d["choice"][:,1],-1)
    rows=consecutive(d,frames)
    if row>=len(rows):
        raise ValueError("没有足够的连续小队窗口")
    samples=prepare(net,data.select(d,rows[row]))
    mem=None
    trace=[]
    for t in range(frames):
        b=data.select(samples,slice(t,t+1))
        mem,p,ix,post,value=net.tick(b,mem,packets([message]) if message and not t else None)
        line=net.voice.generate(post)[0]
        margin=float(margins(net.voice,post,[line])[0])
        trace.append(dict(**summary(b,0,ix),broadcast=margin>=MIN_MARGIN,margin=margin,value=float(value[0]),intent_norm=float(mem.slow.norm()),
                          generated=line.decode("utf8"),payload=line.hex()))
    return dict(trajectory=path.name,input=message,offline=True,frames=trace)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("text",nargs="?",default="")
    ap.add_argument("--weights",type=Path,default=PUB/"inference.pt")
    ap.add_argument("--traj",type=Path)
    ap.add_argument("--row",type=int,default=0)
    ap.add_argument("--frames",type=int,default=4)
    ap.add_argument("-o",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    path=args.traj or OUT/next(f["path"] for f in manifest() if f["set"]=="confirm")
    output=demo_stream(restore(args.weights),path,args.text,args.row,args.frames)
    if args.o:
        write(args.o,output)
    else:
        print(json.dumps(output,ensure_ascii=False,indent=2))

